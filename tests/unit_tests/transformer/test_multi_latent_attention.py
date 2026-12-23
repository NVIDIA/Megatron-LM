# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import contextlib
import functools
import logging
import os
import subprocess
import sys
import warnings
from dataclasses import replace
from inspect import signature
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

import megatron.core.transformer.attention as attention_module
import megatron.core.transformer.multi_latent_attention as mla_module
from megatron.core import parallel_state
from megatron.core.extensions.transformer_engine_spec_provider import TESpecProvider
from megatron.core.fp4_utils import get_fp4_context
from megatron.core.fp8_utils import get_fp8_context
from megatron.core.inference.config import InferenceConfig
from megatron.core.inference.contexts.dynamic_context import DynamicInferenceContext
from megatron.core.inference.inference_request import DynamicInferenceRequest
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.common.embeddings.rope_utils import (
    get_pos_emb_on_this_cp_rank as get_tensor_on_this_cp_rank,
)
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_inference_submodules,
    get_gpt_layer_with_transformer_engine_spec,
    get_gpt_layer_with_transformer_engine_submodules,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_inference_stack_spec
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.layers import ColumnParallelLinear
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.attention import Attention
from megatron.core.transformer.custom_layers.batch_invariant_kernels import set_batch_invariant_mode
from megatron.core.transformer.enums import AttnBackend, AttnMaskType
from megatron.core.transformer.multi_latent_attention import (
    FusedMLASelfAttention,
    MLASelfAttention,
    MLASelfAttentionSubmodules,
    MultiLatentAttention,
)
from megatron.core.transformer.spec_utils import build_module
from megatron.core.transformer.transformer_config import MLATransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.core.typed_torch import apply_module
from megatron.core.utils import is_te_min_version, is_torch_min_version, unwrap_model
from megatron.training.arguments import parse_args
from megatron.training.checkpointing import load_checkpoint, save_checkpoint
from megatron.training.global_vars import set_args
from megatron.training.training import get_model
from megatron.training.utils import get_device_arch_version
from tests.unit_tests.dist_checkpointing import (
    TempNamedDir,
    init_basic_mock_args,
    init_checkpointing_mock_args,
)
from tests.unit_tests.test_utilities import Utils, clear_nvte_env_vars, sync_checkpoint_config
from tests.unit_tests.transformer.packed_seq_test_utils import (
    make_test_packed_seq_params as make_test_packed_seq_params,
)
from tests.unit_tests.transformer.packed_seq_test_utils import (
    make_test_packed_seq_params_with_padding as make_test_packed_seq_params_with_padding,
)

pytestmark = pytest.mark.usefixtures("run_config")


def get_mla_self_attn_submodules(linear_qkv_down_proj=None, qk_layernorm=False):
    submodules = get_gpt_layer_with_transformer_engine_submodules(
        multi_latent_attention=True, qk_layernorm=qk_layernorm
    ).self_attention.submodules
    assert isinstance(submodules, MLASelfAttentionSubmodules)
    if linear_qkv_down_proj is not None:
        submodules.linear_q_down_proj = linear_qkv_down_proj
        submodules.linear_kv_down_proj = linear_qkv_down_proj
    return submodules


def get_fused_mla_submodules(qk_layernorm=False):
    """Get submodules for FusedMLASelfAttention via the mla_down_proj_fusion spec path."""
    submodules = get_gpt_layer_with_transformer_engine_submodules(
        multi_latent_attention=True, mla_down_proj_fusion=True, qk_layernorm=qk_layernorm
    ).self_attention.submodules
    assert isinstance(submodules, MLASelfAttentionSubmodules)
    assert submodules.linear_qkv_down_proj is not None
    return submodules


backend = TESpecProvider()
linear_qkv_down_proj_options = [backend.linear(), backend.column_parallel_linear()]


def _dynamic_flash_attention_call(attention, is_decode_only, absorbed_decode_kernel="flash_mla"):
    """Run a dynamic-batching MLA forward up to the attention kernel and return the kernel's
    bound arguments."""
    attention.eval()
    attention.config.cache_mla_latents = True
    attention.cache_mla_latents = True
    attention.absorbed_decode_kernel = absorbed_decode_kernel

    hidden_states = torch.empty((1, 1, attention.config.hidden_size))
    query = torch.empty((1, 1, 1, 1))
    key = torch.empty_like(query)
    value = torch.empty_like(query)
    block_table = torch.zeros((1, 1), dtype=torch.int32)
    cu_seqlens = torch.tensor([0, 1], dtype=torch.int32)
    sequence_lengths = torch.ones(1, dtype=torch.int32)

    inference_context = mock.Mock()
    inference_context.is_static_batching.return_value = False
    inference_context.is_decode_only.return_value = is_decode_only
    inference_context.cu_query_lengths.return_value = (cu_seqlens, 1)
    inference_context.cu_kv_lengths.return_value = (cu_seqlens, sequence_lengths, 1)

    with (
        mock.patch.object(attention, "prepare_for_absorption"),
        mock.patch.object(
            attention, "get_query_key_value_tensors", return_value=(query, key, value, None, None)
        ),
        mock.patch.object(
            attention,
            "_adjust_key_value_for_inference",
            return_value=(query, key, value, None, AttnMaskType.causal, block_table),
        ),
        mock.patch.object(
            attention,
            "flash_decode_and_prefill",
            side_effect=RuntimeError("flash attention call reached"),
        ) as flash_decode_and_prefill,
        pytest.raises(RuntimeError, match="flash attention call reached"),
    ):
        attention(hidden_states, attention_mask=None, inference_context=inference_context)

    return signature(Attention.flash_decode_and_prefill).bind(
        attention,
        *flash_decode_and_prefill.call_args.args,
        **flash_decode_and_prefill.call_args.kwargs,
    )


def _small_mla_config(rope_type):
    return MLATransformerConfig(
        num_layers=2,
        hidden_size=12,
        num_attention_heads=4,
        use_cpu_initialization=True,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_head_dim=128,
        v_head_dim=128,
        qk_pos_emb_head_dim=64,
        rope_type=rope_type,
        rotary_base=10000,
        original_max_position_embeddings=32,
    )


@pytest.mark.parametrize("rope_type", ('yarn', 'rope'))
class TestParallelMLAAttention:

    @pytest.fixture(scope='function', autouse=True)
    def setup_and_teardown(self, rope_type):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        self.transformer_config = _small_mla_config(rope_type)
        self.parallel_attention = MLASelfAttention(
            self.transformer_config,
            get_mla_self_attn_submodules(),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_input_params_forward(self):
        """
        Test to ensure that MultiLatentAttention has all parameters
        required by the Attention class's forward method.
        """
        # Extract parameters from the forward methods of both Attention and MultiLatentAttention
        attn_params = set(signature(Attention.forward).parameters.keys())
        mla_params = set(signature(MultiLatentAttention.forward).parameters.keys())

        # Identify parameters that are in Attention but missing in MultiLatentAttention
        missing_params = attn_params - mla_params
        assert not missing_params, f"Missing parameters in MultiLatentAttention: {missing_params}"

    def test_constructor(self):
        assert isinstance(self.parallel_attention, MLASelfAttention)
        assert self.parallel_attention.layer_number == 1
        assert self.parallel_attention.linear_q_up_proj.weight.qkv_layout.num_groups == 4
        assert (
            self.parallel_attention.linear_q_up_proj.weight.qkv_layout.projection_split_shapes
            == (128, 64)
        )
        assert self.parallel_attention.linear_kv_up_proj.weight.qkv_layout.num_groups == 4
        assert (
            self.parallel_attention.linear_kv_up_proj.weight.qkv_layout.projection_split_shapes
            == (128, 128)
        )

        num_weights = sum([p.numel() for p in self.parallel_attention.parameters()])
        assert num_weights == 65036

    def test_attention_latent_norm_epsilon_on_fused_projections(self):
        config = MLATransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_head_dim=128,
            v_head_dim=128,
            qk_pos_emb_head_dim=64,
            qk_layernorm=True,
            layernorm_epsilon=1.0e-5,
            attention_latent_norm_epsilon=1.0e-6,
        )
        attention = MLASelfAttention(
            config,
            get_mla_self_attn_submodules(qk_layernorm=True),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
        )

        assert attention.linear_q_up_proj.eps == pytest.approx(1.0e-6)
        assert attention.linear_kv_up_proj.eps == pytest.approx(1.0e-6)

    def test_cpu_forward(self):
        # we can't currently do this because the global memory buffer is on GPU
        pass

    def test_no_rope_rejects_cache_mla_latents(self):
        self.transformer_config.no_rope_freq = [1, 0]
        self.transformer_config.cache_mla_latents = True

        with pytest.raises(
            AssertionError, match="Caching MLA latents is not supported for layers without RoPE"
        ):
            MLASelfAttention(
                self.transformer_config,
                get_mla_self_attn_submodules(),
                layer_number=1,
                attn_mask_type=AttnMaskType.causal,
            )

    def test_gpu_forward(self):
        if is_te_min_version("1.10.0"):
            config = self.parallel_attention.config
            sequence_length = 32
            micro_batch_size = 2

            self.parallel_attention.cuda()

            # [sequence length, batch size, hidden size]
            hidden_states = torch.ones(
                (sequence_length, micro_batch_size, self.parallel_attention.config.hidden_size)
            )
            hidden_states = hidden_states.cuda()

            attention_mask = torch.ones((1, 1, sequence_length, sequence_length), dtype=bool).cuda()

            output, bias = self.parallel_attention(hidden_states, attention_mask)

            assert config.recompute_granularity is None
            assert output.shape[0] == sequence_length
            assert output.shape[1] == micro_batch_size
            assert output.shape[2] == config.hidden_size
            assert bias.shape[0] == config.hidden_size

    def test_gpu_forward_no_rope(self):
        if is_te_min_version("1.10.0"):
            self.transformer_config.no_rope_freq = [1, 0]
            no_rope_attention = MLASelfAttention(
                self.transformer_config,
                get_mla_self_attn_submodules(),
                layer_number=1,
                attn_mask_type=AttnMaskType.causal,
            )
            config = no_rope_attention.config
            sequence_length = 32
            micro_batch_size = 2

            assert not no_rope_attention.use_rope
            assert no_rope_attention.rotary_pos_emb is None

            no_rope_attention.cuda()
            hidden_states = torch.ones(
                (sequence_length, micro_batch_size, config.hidden_size), device="cuda"
            )
            attention_mask = torch.ones(
                (1, 1, sequence_length, sequence_length), dtype=bool, device="cuda"
            )

            output, bias = no_rope_attention(hidden_states, attention_mask)

            assert output.shape == hidden_states.shape
            assert bias.shape == (config.hidden_size,)

    @pytest.mark.experimental
    def test_gpu_forward_with_yarn_rope_fusion(self):
        if self.transformer_config.rope_type == "rope":
            pytest.skip("Rope is not supported for this test")
        if is_te_min_version("1.10.0"):
            transformer_config = self.transformer_config
            transformer_config.apply_rope_fusion = True
            checkpointed_parallel_attention = MLASelfAttention(
                transformer_config,
                get_mla_self_attn_submodules(),
                layer_number=1,
                attn_mask_type=AttnMaskType.causal,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )
            config = checkpointed_parallel_attention.config

            sequence_length = 32
            micro_batch_size = 2

            checkpointed_parallel_attention.cuda()

            # [sequence length, batch size, hidden size]
            hidden_states = torch.ones(
                (
                    sequence_length,
                    micro_batch_size,
                    checkpointed_parallel_attention.config.hidden_size,
                )
            )
            hidden_states = hidden_states.cuda()

            attention_mask = torch.ones((1, 1, sequence_length, sequence_length), dtype=bool).cuda()

            output, bias = checkpointed_parallel_attention(hidden_states, attention_mask)

            assert config.apply_rope_fusion == True

    def test_gpu_forward_thd(self):
        if is_te_min_version("1.10.0"):
            # use flash attention for hopper, future may support fused attention for ampere
            _environ = os.environ.copy()
            os.environ['NVTE_FUSED_ATTN'] = "1"
            os.environ['NVTE_FLASH_ATTN'] = "0"

            config = self.parallel_attention.config
            sequence_length = 32
            micro_batch_size = 1

            self.parallel_attention.cuda().bfloat16()

            # [sequence length, batch size, hidden size]
            hidden_states = torch.ones(
                (sequence_length, micro_batch_size, self.parallel_attention.config.hidden_size)
            )
            hidden_states = hidden_states.cuda().bfloat16()

            attention_mask = None
            packed_seq_params = make_test_packed_seq_params(sequence_length=sequence_length)
            output, bias = self.parallel_attention(
                hidden_states, attention_mask, packed_seq_params=packed_seq_params
            )

            assert config.recompute_granularity is None
            assert output.shape[0] == sequence_length
            assert output.shape[1] == micro_batch_size
            assert output.shape[2] == config.hidden_size
            assert bias.shape[0] == config.hidden_size
            os.environ.clear()
            os.environ.update(_environ)

    def test_gpu_forward_thd_padded(self):
        """Test MLA forward pass with cu_seqlens_q_padded and cu_seqlens_kv_padded."""
        if is_te_min_version("1.10.0"):
            config = self.parallel_attention.config
            sequence_length = 32
            micro_batch_size = 1

            self.parallel_attention.cuda().bfloat16()

            # [sequence length, batch size, hidden size]
            hidden_states = torch.ones(
                (sequence_length, micro_batch_size, self.parallel_attention.config.hidden_size)
            )
            hidden_states = hidden_states.cuda().bfloat16()

            attention_mask = None

            # Create packed seq params with both regular and padded cu_seqlens
            packed_seq_params = make_test_packed_seq_params_with_padding(
                sequence_length=sequence_length
            )

            # Verify that the PackedSeqParams has both regular and padded cu_seqlens
            assert packed_seq_params.cu_seqlens_q is not None
            assert packed_seq_params.cu_seqlens_kv is not None
            assert packed_seq_params.cu_seqlens_q_padded is not None
            assert packed_seq_params.cu_seqlens_kv_padded is not None

            # Test the forward pass with padded cu_seqlens
            output, bias = self.parallel_attention(
                hidden_states, attention_mask, packed_seq_params=packed_seq_params
            )

            assert config.recompute_granularity is None
            assert output.shape[0] == sequence_length
            assert output.shape[1] == micro_batch_size
            assert output.shape[2] == config.hidden_size
            assert bias.shape[0] == config.hidden_size

            # Test that the get_query_key_value_tensors function properly handles padded cu_seqlens
            query, key, value, q_compressed, kv_compressed = (
                self.parallel_attention.get_query_key_value_tensors(
                    hidden_states, None, None, packed_seq_params, None
                )
            )

            assert query is not None
            assert key is not None
            assert value is not None
            assert q_compressed is not None
            assert kv_compressed is not None
            assert query.is_contiguous()
            assert key.is_contiguous()
            assert value.is_contiguous()

    def test_gpu_forward_thd_qv_head_dim_mismatch(self):
        """Test THD MLA path when q and v head dimensions differ."""
        if is_te_min_version("1.10.0"):
            transformer_config = MLATransformerConfig(
                num_layers=2,
                hidden_size=12,
                num_attention_heads=4,
                use_cpu_initialization=True,
                q_lora_rank=32,
                kv_lora_rank=32,
                qk_head_dim=128,
                v_head_dim=64,
                qk_pos_emb_head_dim=64,
                rope_type=self.transformer_config.rope_type,
                rotary_base=self.transformer_config.rotary_base,
                original_max_position_embeddings=self.transformer_config.original_max_position_embeddings,
            )
            mismatch_attention = MLASelfAttention(
                transformer_config,
                get_mla_self_attn_submodules(),
                layer_number=1,
                attn_mask_type=AttnMaskType.causal,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )

            sequence_length = 32
            micro_batch_size = 1

            mismatch_attention.cuda().bfloat16()

            # [sequence length, batch size, hidden size]
            hidden_states = torch.ones(
                (sequence_length, micro_batch_size, transformer_config.hidden_size)
            )
            hidden_states = hidden_states.cuda().bfloat16()

            attention_mask = None
            with mock.patch.dict(
                os.environ, {"NVTE_FUSED_ATTN": "1", "NVTE_FLASH_ATTN": "0"}, clear=False
            ):
                packed_seq_params = make_test_packed_seq_params(sequence_length=sequence_length)

                query, key, value, q_compressed, kv_compressed = (
                    mismatch_attention.get_query_key_value_tensors(
                        hidden_states, None, None, packed_seq_params, None
                    )
                )

                assert query is not None
                assert key is not None
                assert value is not None
                assert q_compressed is not None
                assert kv_compressed is not None
                assert query.shape[-1] != value.shape[-1]

                output, bias = mismatch_attention(
                    hidden_states, attention_mask, packed_seq_params=packed_seq_params
                )

                assert output.shape[0] == sequence_length
                assert output.shape[1] == micro_batch_size
                assert output.shape[2] == transformer_config.hidden_size
                assert bias.shape[0] == transformer_config.hidden_size

    def test_checkpointed_gpu_forward(self):
        if is_te_min_version("1.10.0"):
            transformer_config = self.transformer_config
            transformer_config.recompute_granularity = 'selective'
            checkpointed_parallel_attention = MLASelfAttention(
                transformer_config,
                get_mla_self_attn_submodules(),
                layer_number=1,
                attn_mask_type=AttnMaskType.causal,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )
            config = checkpointed_parallel_attention.config

            sequence_length = 32
            micro_batch_size = 2

            checkpointed_parallel_attention.cuda()

            # [sequence length, batch size, hidden size]
            hidden_states = torch.ones(
                (
                    sequence_length,
                    micro_batch_size,
                    checkpointed_parallel_attention.config.hidden_size,
                )
            )
            hidden_states = hidden_states.cuda()

            attention_mask = torch.ones((1, 1, sequence_length, sequence_length), dtype=bool).cuda()

            output, bias = checkpointed_parallel_attention(hidden_states, attention_mask)

            assert config.recompute_granularity == 'selective'
            assert "core_attn" in config.recompute_modules
            assert output.shape[0] == sequence_length
            assert output.shape[1] == micro_batch_size
            assert output.shape[2] == config.hidden_size
            assert bias.shape[0] == config.hidden_size

    def test_up_proj_recomputed_gpu_forward(self):
        if is_te_min_version("1.10.0"):
            transformer_config = self.transformer_config
            transformer_config.recompute_granularity = 'selective'
            transformer_config.recompute_modules = ["mla_up_proj"]
            checkpointed_parallel_attention = MLASelfAttention(
                transformer_config,
                get_mla_self_attn_submodules(),
                layer_number=1,
                attn_mask_type=AttnMaskType.causal,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )
            config = checkpointed_parallel_attention.config

            sequence_length = 32
            micro_batch_size = 2

            checkpointed_parallel_attention.cuda()

            # [sequence length, batch size, hidden size]
            hidden_states = torch.ones(
                (
                    sequence_length,
                    micro_batch_size,
                    checkpointed_parallel_attention.config.hidden_size,
                )
            )
            hidden_states = hidden_states.cuda()

            q, k, v, q_compressed, kv_compressed = (
                checkpointed_parallel_attention.get_query_key_value_tensors(hidden_states)
            )
            assert q.is_contiguous()
            assert k.is_contiguous()
            assert v.is_contiguous()

            attention_mask = torch.ones((1, 1, sequence_length, sequence_length), dtype=bool).cuda()

            output, bias = checkpointed_parallel_attention(hidden_states, attention_mask)

            assert checkpointed_parallel_attention.recompute_up_proj == True
            assert output.shape[0] == sequence_length
            assert output.shape[1] == micro_batch_size
            assert output.shape[2] == config.hidden_size
            assert bias.shape[0] == config.hidden_size


@pytest.mark.parametrize("rope_type", ('yarn', 'rope'))
class TestMLADynamicInferenceDispatch:
    """Which path a dynamic-batching MLA step takes to the attention kernel, and what it hands
    the kernel. The layer is real; the inference context and the kernel calls are mocks."""

    @classmethod
    def setup_class(cls):
        Utils.initialize_model_parallel(1, 1)

    @classmethod
    def teardown_class(cls):
        Utils.destroy_model_parallel()

    @pytest.fixture(scope='function', autouse=True)
    def build_attention(self, rope_type):
        # Clear TE's attention variables, which conftest's set_env sets before each test, as
        # Utils.initialize_model_parallel does: TE attention layers read them as they are built.
        clear_nvte_env_vars()
        model_parallel_cuda_manual_seed(123)
        self.transformer_config = _small_mla_config(rope_type)
        self.parallel_attention = MLASelfAttention(
            self.transformer_config,
            get_mla_self_attn_submodules(),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

    @pytest.mark.parametrize("absorbed_decode_kernel", ["flash_mla", None])
    @pytest.mark.parametrize("batch_invariant_mode", [False, True])
    @pytest.mark.parametrize("is_decode_only", [False, True])
    def test_dynamic_inference_forwards_decode_only_to_flash_attention(
        self, is_decode_only, batch_invariant_mode, absorbed_decode_kernel
    ):
        """Test that MLA runs the absorbed decode kernel for decode-only steps, except in
        batch-invariant mode and on devices without one, where every step runs the varlen
        kernel."""
        attention = self.parallel_attention
        attention.batch_invariant_mode = batch_invariant_mode
        flash_call = _dynamic_flash_attention_call(
            attention, is_decode_only, absorbed_decode_kernel
        )
        absorbed = (
            is_decode_only and not batch_invariant_mode and absorbed_decode_kernel is not None
        )
        assert flash_call.arguments["is_decode_only"] is absorbed

    @pytest.mark.parametrize("absorbed_decode_kernel", ["flash_mla", None])
    @pytest.mark.parametrize("batch_invariant_mode", [False, True])
    @pytest.mark.parametrize("is_decode_only", [False, True])
    def test_dynamic_inference_up_projects_cached_latents_unless_absorbed(
        self, is_decode_only, batch_invariant_mode, absorbed_decode_kernel
    ):
        """Test that the cached latents are up-projected to keys and values for every step that
        does not run absorbed attention."""
        attention = self.parallel_attention
        attention.eval()
        attention.config.cache_mla_latents = True
        attention.cache_mla_latents = True
        attention.absorbed_decode_kernel = absorbed_decode_kernel
        attention.batch_invariant_mode = batch_invariant_mode

        latents = torch.empty((1, 1, 1))
        block_table = torch.zeros((1, 1), dtype=torch.int32)
        inference_context = mock.Mock()
        inference_context.is_static_batching.return_value = False
        inference_context.is_decode_only.return_value = is_decode_only
        inference_context.use_flashinfer_fused_rope = False
        inference_context.key_value_cache.return_value = (latents, None, block_table)

        with mock.patch.object(
            attention, "uncompress_kv_from_cache", return_value=(latents, latents)
        ) as uncompress_kv_from_cache:
            attention._adjust_key_value_for_inference(
                inference_context, latents, latents, None, rotary_pos_emb=None
            )
        absorbed = (
            is_decode_only and not batch_invariant_mode and absorbed_decode_kernel is not None
        )
        assert uncompress_kv_from_cache.called is not absorbed

    @pytest.mark.skipif(not is_te_min_version("2.8.0"), reason="softmax_type requires TE >= 2.8.0")
    @pytest.mark.parametrize("softmax_type", ["off-by-one", "learnable"])
    @pytest.mark.parametrize("is_decode_only", [False, True])
    def test_dynamic_inference_forwards_sink_offset_to_flash_attention(
        self, softmax_type, is_decode_only
    ):
        """Test that MLA hands its per-head sink logits to the dynamic-batching kernel."""
        config = replace(self.transformer_config, softmax_type=softmax_type)
        attention = MLASelfAttention(
            config,
            get_mla_self_attn_submodules(),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
        )
        expected = attention._get_inference_softmax_offset()
        assert expected.shape == (attention.num_attention_heads_per_partition,)

        flash_call = _dynamic_flash_attention_call(attention, is_decode_only)
        softmax_offset = flash_call.arguments.get("softmax_offset")
        assert softmax_offset is not None and torch.equal(softmax_offset, expected)


@pytest.mark.parametrize("linear_qkv_down_proj", linear_qkv_down_proj_options)
class TestSequenceParallelMLAAttention:
    @pytest.fixture(scope='function', autouse=True)
    def setup_method(self, linear_qkv_down_proj):
        self.tensor_parallel_size = 2
        Utils.initialize_model_parallel(self.tensor_parallel_size, 1)
        model_parallel_cuda_manual_seed(123)
        self.transformer_config = MLATransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_head_dim=128,
            v_head_dim=128,
            qk_pos_emb_head_dim=64,
            rotary_base=10000,
            original_max_position_embeddings=64,
            tensor_model_parallel_size=self.tensor_parallel_size,
            sequence_parallel=True,
        )
        self.parallel_attention = MLASelfAttention(
            self.transformer_config,
            get_mla_self_attn_submodules(linear_qkv_down_proj=linear_qkv_down_proj),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_gpu_forward(self):
        if is_te_min_version("1.10.0"):
            config = self.parallel_attention.config
            sequence_length = 64
            sub_sequence_length = sequence_length // self.tensor_parallel_size
            micro_batch_size = 2

            self.parallel_attention.cuda()

            # [sequence length, batch size, hidden size]
            hidden_states = torch.ones(
                (sub_sequence_length, micro_batch_size, self.parallel_attention.config.hidden_size)
            )
            hidden_states = hidden_states.cuda()

            attention_mask = torch.ones((1, 1, sequence_length, sequence_length), dtype=bool).cuda()

            output, bias = self.parallel_attention(hidden_states, attention_mask)

            assert config.recompute_granularity is None
            assert output.shape[0] == sub_sequence_length
            assert output.shape[1] == micro_batch_size
            assert output.shape[2] == config.hidden_size
            assert bias.shape[0] == config.hidden_size


class TestMLALatentPoolUpProjection:
    """Prefill and mixed steps up-project the layer's whole latent pool, including unused, freed
    and never-written blocks. A request's keys and values must not depend on those blocks; under
    a per-tensor FP8 recipe they would if the pool were quantized with one scale."""

    kv_lora_rank = 64
    qk_pos_emb_head_dim = 32
    block_size = 64
    pool_blocks = 8
    used_blocks = 3

    @classmethod
    def setup_class(cls):
        Utils.initialize_model_parallel(1, 1)

    @classmethod
    def teardown_class(cls):
        Utils.destroy_model_parallel()

    def setup_method(self, method):
        # Clear TE's attention variables, which conftest's set_env sets before each test, as
        # Utils.initialize_model_parallel does: TE attention layers read them as they are built.
        clear_nvte_env_vars()
        model_parallel_cuda_manual_seed(123)

    def _attention(self, fp8_recipe):
        # The same weights on every call, so each fill can get a fresh layer.
        model_parallel_cuda_manual_seed(123)
        quantization = dict(fp8="e4m3", fp8_recipe=fp8_recipe) if fp8_recipe else {}
        config = MLATransformerConfig(
            num_layers=1,
            hidden_size=256,
            num_attention_heads=8,
            q_lora_rank=64,
            kv_lora_rank=self.kv_lora_rank,
            qk_head_dim=64,
            qk_pos_emb_head_dim=self.qk_pos_emb_head_dim,
            v_head_dim=64,
            qk_layernorm=True,
            normalization="RMSNorm",
            add_bias_linear=False,
            rope_type="rope",
            bf16=True,
            params_dtype=torch.bfloat16,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            cache_mla_latents=True,
            **quantization,
        )
        submodules = get_gpt_layer_with_transformer_engine_submodules(
            multi_latent_attention=True, qk_layernorm=True
        ).self_attention.submodules
        attention = MLASelfAttention(
            config, submodules, layer_number=1, attn_mask_type=AttnMaskType.causal
        )
        attention = attention.cuda().eval()
        with torch.no_grad():
            attention.prepare_for_absorption()
        return attention

    def _used_keys_and_values(self, attention, unused_fill):
        generator = torch.Generator(device="cuda").manual_seed(11)
        pool = torch.randn(
            self.pool_blocks,
            self.block_size,
            self.kv_lora_rank + self.qk_pos_emb_head_dim,
            generator=generator,
            device="cuda",
        ).bfloat16()
        pool[self.used_blocks :] = unused_fill
        # Two steps, each in the context TransformerBlock runs each layer in: under delayed
        # scaling the second quantizes with the scale derived from the first one's amax.
        for _ in range(2):
            with torch.no_grad(), get_fp8_context(attention.config):
                key, value = attention.uncompress_kv_from_cache(pool)
        return key[: self.used_blocks], value[: self.used_blocks]

    @pytest.mark.parametrize(
        "fp8_recipe", [None, "tensorwise", "delayed"], ids=["bf16", "fp8-tensorwise", "fp8-delayed"]
    )
    @pytest.mark.parametrize(
        "unused_fill", [1e4, float("inf"), float("nan")], ids=["large", "inf", "nan"]
    )
    def test_used_blocks_ignore_unused_blocks(self, fp8_recipe, unused_fill):
        if fp8_recipe:
            from transformer_engine.pytorch.fp8 import FP8GlobalStateManager, check_fp8_support

            fp8_available, reason = check_fp8_support()
            if not fp8_available:
                pytest.skip(reason)
        attention = self._attention(fp8_recipe)
        if fp8_recipe:
            with get_fp8_context(attention.config):
                assert FP8GlobalStateManager.is_fp8_enabled()

        # A fresh layer per fill, so that delayed scaling starts each from the same amax history.
        key, value = self._used_keys_and_values(attention, 0.0)
        poisoned_key, poisoned_value = self._used_keys_and_values(
            self._attention(fp8_recipe), unused_fill
        )

        assert torch.isfinite(key).all() and torch.isfinite(value).all()
        assert torch.equal(poisoned_key, key) and torch.equal(poisoned_value, value)


class _AttentionKernelReached(Exception):
    """Raised by a stubbed attention kernel to end the forward once its inputs are captured."""


@pytest.mark.parametrize(
    "kv_norm",
    [
        "fused",
        pytest.param(
            "disabled",
            marks=pytest.mark.skip(
                reason="Needs NVIDIA/Megatron-LM#8570: without it, prepare_for_absorption "
                "fails on a linear_kv_up_proj without a fused KV norm, since it tries to split "
                "off a norm that is not there."
            ),
        ),
    ],
)
@pytest.mark.parametrize("linear_qkv_down_proj", linear_qkv_down_proj_options)
class TestSequenceParallelMLALatentCache:
    """Dynamic batching with cached latents at TP=2 with sequence parallelism, which the
    inference-optimized layers require for TP > 1. The dynamic context is real; the attention
    kernel (flash_decode_and_prefill) is stubbed, so FlashAttention and FlashMLA are not needed.

    The KV norm is either fused into linear_kv_up_proj, which prepare_for_absorption splits into
    a norm and a column-parallel linear, or disabled, so that linear_kv_up_proj is an
    InferenceColumnParallelLinear, which all-gathers its input at TP > 1.
    """

    tensor_parallel_size = 2
    prompt_len = 100

    @pytest.fixture(scope="class", autouse=True)
    def tensor_parallel_groups(self):
        """One TP=2 setup for the class: tearing down groups whose NCCL communicators ran costs
        about 0.35 s each time."""
        Utils.initialize_model_parallel(self.tensor_parallel_size, 1)
        yield
        Utils.destroy_model_parallel()

    @pytest.fixture(scope="function", autouse=True)
    def setup_and_teardown(self, linear_qkv_down_proj, kv_norm):
        model_parallel_cuda_manual_seed(123)
        qk_layernorm = kv_norm == "fused"
        config = MLATransformerConfig(
            num_layers=1,
            hidden_size=512,
            num_attention_heads=16,
            q_lora_rank=128,
            kv_lora_rank=512,
            qk_head_dim=64,
            qk_pos_emb_head_dim=64,
            v_head_dim=128,
            qk_layernorm=qk_layernorm,
            normalization="RMSNorm",
            add_bias_linear=False,
            transformer_impl="inference_optimized",
            rope_type="rope",
            bf16=True,
            params_dtype=torch.bfloat16,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            cache_mla_latents=True,
            tensor_model_parallel_size=self.tensor_parallel_size,
            sequence_parallel=True,
        )
        spec = get_gpt_layer_with_inference_submodules(
            qk_layernorm=qk_layernorm, multi_latent_attention=True
        ).self_attention
        spec.submodules.linear_q_down_proj = linear_qkv_down_proj
        spec.submodules.linear_kv_down_proj = linear_qkv_down_proj
        self.attention = build_module(spec, config=config, layer_number=1).cuda().eval()
        yield
        SymmetricMemoryManager.destroy()  # its buffer is registered on this TP group

    def _context(self):
        context = DynamicInferenceContext(
            model_config=self.attention.config,
            inference_config=InferenceConfig(
                max_sequence_length=256,
                buffer_size_gb=0.02,
                paused_buffer_size_gb=0.002,
                block_size_tokens=64,  # required with cache_mla_latents
                max_tokens=1024,
                max_requests=40,
                num_cuda_graphs=None,
                use_flashinfer_fused_rope=False,
                unified_memory_level=0,
            ),
        )
        context.add_request(
            DynamicInferenceRequest(
                request_id=0,
                prompt_tokens=torch.arange(1, self.prompt_len + 1, device="cpu"),
                sampling_params=SamplingParams(num_tokens_to_generate=4, termination_id=-1),
            )
        )
        return context

    def _step(self, context, seed):
        """Run a step on this rank's sequence shard of random hidden states, the same on every
        rank. Returns the hidden states of all tokens and the query, key and value the attention
        kernel received."""
        context.initialize_attention_state()
        generator = torch.Generator(device="cuda").manual_seed(seed)
        hidden_states = torch.randn(
            context.padded_active_token_count,
            1,
            self.attention.config.hidden_size,
            device="cuda",
            generator=generator,
        ).to(torch.bfloat16)
        tp_group = self.attention.pg_collection.tp
        with (
            mock.patch.object(
                self.attention, "flash_decode_and_prefill", side_effect=_AttentionKernelReached
            ) as flash_decode_and_prefill,
            pytest.raises(_AttentionKernelReached),
            torch.no_grad(),
        ):
            self.attention(
                hidden_states.chunk(tp_group.size())[tp_group.rank()],
                attention_mask=None,
                inference_context=context,
            )
        query, key, value = flash_decode_and_prefill.call_args.args[:3]
        return hidden_states, query, key, value

    def _check_cached_latents(self, context, hidden_states):
        """Check the latent cache entries of the step's tokens: every rank holds the whole latent
        of every token, the same on all ranks, and its latent part is the normalized KV
        down-projection of the token's hidden state. Returns the entries and their slots."""
        config = self.attention.config
        tp_group = self.attention.pg_collection.tp
        num_tokens = context.active_token_count
        blocks = context.gpu_view.token_to_block_idx[:num_tokens]
        positions = context.gpu_view.token_to_local_position_within_kv_block[:num_tokens]
        latents = context.memory_buffer[0, blocks, positions]

        # Collectives first, so that a failed check cannot leave a rank waiting in one.
        latents_by_rank = [torch.empty_like(latents) for _ in range(tp_group.size())]
        torch.distributed.all_gather(latents_by_rank, latents, group=tp_group)
        weight = self.attention.linear_kv_down_proj.weight.detach()
        if weight.size(0) != config.kv_lora_rank + config.qk_pos_emb_head_dim:
            # Column-parallel down-projection: gather its output features.
            shards = [torch.empty_like(weight) for _ in range(tp_group.size())]
            torch.distributed.all_gather(shards, weight, group=tp_group)
            weight = torch.cat(shards)

        for rank_latents in latents_by_rank:
            assert torch.equal(rank_latents, latents)
        kv_compressed = (hidden_states[:num_tokens, 0] @ weight.t())[:, : config.kv_lora_rank]
        with torch.no_grad():
            expected = self.attention.kv_layernorm(kv_compressed)
        torch.testing.assert_close(latents[:, : config.kv_lora_rank], expected)
        return latents, blocks, positions

    def test_prefill_up_projects_whole_cached_latents(self):
        """A prefill step caches every token's whole latent on each rank, then up-projects all
        cached latents for this rank's heads, without gathering them across ranks."""
        config = self.attention.config
        heads = self.attention.num_attention_heads_per_partition
        context = self._context()
        hidden_states, query, key, value = self._step(context, seed=1)
        assert not context.is_decode_only()
        latents, blocks, positions = self._check_cached_latents(context, hidden_states)

        # The query covers every token of the step.
        assert query.shape == (
            context.padded_active_token_count,
            1,
            heads,
            self.attention.q_head_dim,
        )
        # Keys and values cover every cache slot.
        cache_slots = context.memory_buffer.shape[1:3]
        assert key.shape == (*cache_slots, heads, self.attention.q_head_dim)
        assert value.shape == (*cache_slots, heads, config.v_head_dim)

        up_proj_weight = self.attention.linear_kv_up_proj_linear.weight.detach()
        kv = (latents[:, : config.kv_lora_rank] @ up_proj_weight.t()).view(
            -1, heads, config.qk_head_dim + config.v_head_dim
        )
        k_no_pe, expected_value = kv.split([config.qk_head_dim, config.v_head_dim], dim=-1)
        torch.testing.assert_close(key[blocks, positions, :, : config.qk_head_dim], k_no_pe)
        torch.testing.assert_close(value[blocks, positions], expected_value)
        assert torch.equal(
            key[blocks, positions, :, config.qk_head_dim :],
            latents[:, None, config.kv_lora_rank :].expand(-1, heads, -1),
        )

    def test_decode_absorbs_every_token(self):
        """After a prefill, a decode-only step caches the new token's whole latent on each rank
        and builds the absorbed query of every token, attending to the latent cache."""
        config = self.attention.config
        context = self._context()
        self._step(context, seed=1)
        context.update_requests(
            active_requests_mask=torch.ones(1, dtype=torch.int32),
            new_tokens=torch.zeros(1, dtype=torch.int64),
        )
        hidden_states, query, key, value = self._step(context, seed=2)
        assert context.is_decode_only()
        self._check_cached_latents(context, hidden_states)

        assert query.shape == (
            context.padded_active_token_count,
            1,
            self.attention.num_attention_heads_per_partition,
            config.kv_lora_rank + config.qk_pos_emb_head_dim,
        )
        assert key.shape == context.memory_buffer.shape[1:]
        assert value is None


@pytest.mark.parametrize("linear_qkv_down_proj", linear_qkv_down_proj_options)
class TestTensorParallelMLAAttention:
    @pytest.fixture(scope='function', autouse=True)
    def setup_method(self, linear_qkv_down_proj):
        self.tensor_parallel_size = 2
        Utils.initialize_model_parallel(self.tensor_parallel_size, 1)
        model_parallel_cuda_manual_seed(123)
        self.transformer_config = MLATransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_head_dim=128,
            v_head_dim=128,
            qk_pos_emb_head_dim=64,
            rotary_base=10000,
            original_max_position_embeddings=64,
            tensor_model_parallel_size=self.tensor_parallel_size,
            sequence_parallel=False,
        )
        self.parallel_attention = MLASelfAttention(
            self.transformer_config,
            get_mla_self_attn_submodules(linear_qkv_down_proj=linear_qkv_down_proj),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_gpu_forward(self):
        if is_te_min_version("1.10.0"):
            config = self.parallel_attention.config
            sequence_length = 64
            micro_batch_size = 2

            self.parallel_attention.cuda()

            # [sequence length, batch size, hidden size]
            hidden_states = torch.ones(
                (sequence_length, micro_batch_size, self.parallel_attention.config.hidden_size)
            )
            hidden_states = hidden_states.cuda()

            attention_mask = torch.ones((1, 1, sequence_length, sequence_length), dtype=bool).cuda()

            output, bias = self.parallel_attention(hidden_states, attention_mask)

            assert config.recompute_granularity is None
            assert output.shape[0] == sequence_length
            assert output.shape[1] == micro_batch_size
            assert output.shape[2] == config.hidden_size
            assert bias.shape[0] == config.hidden_size


@pytest.mark.experimental
@pytest.mark.skipif(
    not is_te_min_version("2.5.0", check_equality=True),
    reason="Requires TransformerEngine >= 2.5.0",
)
@pytest.mark.parametrize(
    ("rope_type", "apply_rope_fusion"),
    (('rope', False), ('rope', True), ('yarn', False), ('yarn', True)),
)
class TestContextParallelMLAAttention:

    @pytest.fixture(scope='function', autouse=True)
    def setup_method(self, rope_type, apply_rope_fusion):
        self.context_parallel_size = 4
        Utils.initialize_model_parallel(1, 1, context_parallel_size=self.context_parallel_size)
        model_parallel_cuda_manual_seed(123)
        self.transformer_config = MLATransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_head_dim=128,
            v_head_dim=128,
            qk_pos_emb_head_dim=64,
            rotary_base=10000,
            original_max_position_embeddings=64,
            context_parallel_size=self.context_parallel_size,
            bf16=True,
            rope_type=rope_type,
            apply_rope_fusion=apply_rope_fusion,
        )
        self.parallel_attention = MLASelfAttention(
            self.transformer_config,
            get_mla_self_attn_submodules(),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        ).bfloat16()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_gpu_forward(self):
        if is_te_min_version("2.5.0", check_equality=True):
            config = self.parallel_attention.config
            sequence_length = 64
            micro_batch_size = 2

            self.parallel_attention.cuda()

            # [sequence length, batch size, hidden size]
            hidden_states = torch.ones(
                (
                    sequence_length // self.context_parallel_size,
                    micro_batch_size,
                    self.parallel_attention.config.hidden_size,
                )
            ).bfloat16()
            hidden_states = hidden_states.cuda()

            attention_mask = torch.ones((1, 1, sequence_length, sequence_length), dtype=bool).cuda()

            output, bias = self.parallel_attention(hidden_states, attention_mask)

            assert config.recompute_granularity is None
            assert output.shape[0] == sequence_length // self.context_parallel_size
            assert output.shape[1] == micro_batch_size
            assert output.shape[2] == config.hidden_size
            assert bias.shape[0] == config.hidden_size

    def test_gpu_forward_thd(self):
        if is_te_min_version("2.5.0", check_equality=True):
            config = self.parallel_attention.config
            sequence_length = 128
            micro_batch_size = 1
            cu_seqlens = [0, 16, 48, 64, 128]
            self.parallel_attention.cuda()

            # [sequence length, batch size, hidden size]
            hidden_states = torch.ones(
                (
                    sequence_length // self.context_parallel_size,
                    micro_batch_size,
                    self.parallel_attention.config.hidden_size,
                )
            ).bfloat16()
            hidden_states = hidden_states.cuda()

            attention_mask = None
            packed_seq_params = make_test_packed_seq_params(cu_seqlens=cu_seqlens)

            output, bias = self.parallel_attention(
                hidden_states, attention_mask, packed_seq_params=packed_seq_params
            )

            assert config.recompute_granularity is None
            assert output.shape[0] == sequence_length // self.context_parallel_size
            assert output.shape[1] == micro_batch_size
            assert output.shape[2] == config.hidden_size
            assert bias.shape[0] == config.hidden_size


@pytest.mark.parametrize("gate_granularity", ("elementwise", "headwise"))
class TestMLAOutputGate:

    @pytest.fixture(scope='function', autouse=True)
    def setup_and_teardown(self, gate_granularity):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        self.transformer_config = MLATransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_head_dim=128,
            v_head_dim=128,
            qk_pos_emb_head_dim=64,
            rope_type="yarn",
            rotary_base=10000,
            original_max_position_embeddings=32,
            attention_output_gate=True,
            gated_attention_proj_granularity=gate_granularity,
        )
        self.parallel_attention = MLASelfAttention(
            self.transformer_config,
            get_mla_self_attn_submodules(),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
        )

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_constructor_builds_configured_gate_projection(self, gate_granularity):
        gate = self.parallel_attention.linear_gate
        assert gate is not None
        expected_projection_size = (
            self.parallel_attention.query_projection_size
            if gate_granularity == "elementwise"
            else self.transformer_config.num_attention_heads
        )
        assert gate.weight.shape == (expected_projection_size, self.transformer_config.hidden_size)
        assert gate.bias is None or gate.bias.numel() == 0

    def test_gate_matches_independent_fp32_sigmoid_reference(self, gate_granularity):
        output_size = self.parallel_attention.query_projection_size
        core_attn_out = torch.linspace(-2.0, 2.0, 2 * output_size, dtype=torch.bfloat16).view(
            2, 1, output_size
        )
        gate_size = (
            output_size
            if gate_granularity == "elementwise"
            else self.transformer_config.num_attention_heads
        )
        gate = torch.linspace(-4.0, 4.0, 2 * gate_size, dtype=torch.bfloat16).view(2, 1, gate_size)

        output = self.parallel_attention._apply_mla_output_gate(core_attn_out, gate)
        reference_scale = torch.sigmoid(gate.float()).to(core_attn_out.dtype)
        if gate_granularity == "headwise":
            reference_scale = torch.repeat_interleave(
                reference_scale, self.transformer_config.v_head_dim, dim=-1
            )
        expected = core_attn_out * reference_scale

        assert output.dtype == core_attn_out.dtype
        torch.testing.assert_close(output, expected, atol=0, rtol=0)

    def test_gate_matches_fp32_sigmoid_reference_vjp(self, gate_granularity):
        generator = torch.Generator().manual_seed(20260814)
        output_size = self.parallel_attention.query_projection_size
        gate_size = (
            output_size
            if gate_granularity == "elementwise"
            else self.transformer_config.num_attention_heads
        )
        gate_input = torch.randn((8, 1, gate_size), generator=generator, dtype=torch.bfloat16)
        core_output = torch.randn((8, 1, output_size), generator=generator, dtype=torch.bfloat16)
        output_gradient = torch.randn(core_output.shape, generator=generator, dtype=torch.bfloat16)

        actual_gate = gate_input.detach().clone().requires_grad_(True)
        actual_core = core_output.detach().clone().requires_grad_(True)
        actual_output = self.parallel_attention._apply_mla_output_gate(actual_core, actual_gate)
        actual_gradients = torch.autograd.grad(
            actual_output, (actual_gate, actual_core), output_gradient
        )

        sigmoid_fp32 = torch.sigmoid(gate_input.float())
        native_scale = sigmoid_fp32.to(core_output.dtype)
        if gate_granularity == "headwise":
            native_scale = torch.repeat_interleave(
                native_scale, self.transformer_config.v_head_dim, dim=-1
            )
            expected_core_gradient = output_gradient * native_scale
            head_shape = (*core_output.shape[:-1], gate_size, self.transformer_config.v_head_dim)
            scale_gradient = (
                output_gradient.float().view(head_shape) * core_output.float().view(head_shape)
            ).sum(dim=-1)
            # The fused broadcast reduction returns a native-dtype gradient to the
            # FP32-sigmoid cast before applying the sigmoid derivative.
            scale_gradient = scale_gradient.to(gate_input.dtype).float()
        else:
            expected_core_gradient = output_gradient * native_scale
            scale_gradient = (output_gradient * core_output).float()

        expected_output = core_output * native_scale
        expected_gate_gradient = (scale_gradient * sigmoid_fp32 * (1.0 - sigmoid_fp32)).to(
            gate_input.dtype
        )

        torch.testing.assert_close(actual_output, expected_output, atol=0, rtol=0)
        torch.testing.assert_close(actual_gradients[0], expected_gate_gradient)
        torch.testing.assert_close(actual_gradients[1], expected_core_gradient)

    def test_missing_gate_spec_raises(self):
        submodules = get_mla_self_attn_submodules()
        submodules.linear_gate = None
        with pytest.raises(ValueError, match="linear_gate module spec"):
            MLASelfAttention(
                self.transformer_config,
                submodules,
                layer_number=1,
                attn_mask_type=AttnMaskType.causal,
            )

    def test_fused_down_projection_is_rejected(self, gate_granularity):
        with pytest.raises(ValueError, match="does not support fused down projections"):
            MLATransformerConfig(
                num_layers=2,
                hidden_size=12,
                num_attention_heads=4,
                q_lora_rank=32,
                kv_lora_rank=32,
                qk_head_dim=128,
                v_head_dim=128,
                qk_pos_emb_head_dim=64,
                rope_type=self.transformer_config.rope_type,
                rotary_base=10000,
                original_max_position_embeddings=32,
                attention_output_gate=True,
                gated_attention_proj_granularity=gate_granularity,
                mla_down_proj_fusion=True,
            )

    def test_gpu_forward_thd(self):
        if not is_te_min_version("1.10.0"):
            pytest.skip("MLA requires TransformerEngine >= 1.10.0")

        attention = self.parallel_attention.cuda().bfloat16()
        call_order = []
        core_attention_hook = attention.core_attention.register_forward_pre_hook(
            lambda *_: call_order.append("core_attention")
        )
        gate_projection_hook = attention.linear_gate.register_forward_pre_hook(
            lambda *_: call_order.append("linear_gate")
        )
        sequence_length = 32
        hidden_states = torch.ones(
            (sequence_length, 1, self.transformer_config.hidden_size),
            device='cuda',
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        packed_seq_params = make_test_packed_seq_params(sequence_length=sequence_length)

        try:
            with mock.patch.dict(
                os.environ, {"NVTE_FUSED_ATTN": "1", "NVTE_FLASH_ATTN": "0"}, clear=False
            ):
                output, bias = attention(
                    hidden_states, attention_mask=None, packed_seq_params=packed_seq_params
                )
                output.sum().backward()
        finally:
            core_attention_hook.remove()
            gate_projection_hook.remove()

        assert call_order == ["core_attention", "linear_gate"]
        assert output.shape == hidden_states.shape
        assert bias.shape == (self.transformer_config.hidden_size,)
        assert hidden_states.grad is not None
        assert attention.linear_gate.weight.grad is not None


@pytest.mark.parametrize("rope_type", ('yarn', 'rope'))
class TestParallelMLAAttentionPrecision:

    @pytest.fixture(scope='function', autouse=True)
    def setup_and_teardown(self, rope_type):
        self._environ_backup = os.environ.copy()
        os.environ['NVTE_ALLOW_NONDETERMINISTIC_ALGO'] = "0"
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        self.transformer_config = MLATransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_head_dim=128,
            v_head_dim=128,
            qk_pos_emb_head_dim=64,
            rope_type=rope_type,
            rotary_base=10000,
            original_max_position_embeddings=32,
            deterministic_mode=True,
            hidden_dropout=0.0,
            attention_dropout=0.0,
        )
        self.parallel_attention = MLASelfAttention(
            self.transformer_config,
            get_mla_self_attn_submodules(),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

    def teardown_method(self, method):
        os.environ.clear()
        os.environ.update(self._environ_backup)
        Utils.destroy_model_parallel()

    def test_gpu_forward_thd_precision(self):
        if is_te_min_version("1.10.0"):
            # use flash attention for hopper, future may support fused attention for ampere
            _environ = os.environ.copy()
            os.environ['NVTE_FUSED_ATTN'] = "1"
            os.environ['NVTE_FLASH_ATTN'] = "0"

            config = self.parallel_attention.config

            self.parallel_attention.cuda().bfloat16()

            # Input shape
            sequence_length = 32
            micro_batch_size = 4
            cu_seqlens = [0, 32, 64, 96, 128]
            # sbhd input shape: [sequence length, batch size, hidden size]
            hidden_states_sbhd = torch.rand(
                (sequence_length, micro_batch_size, self.parallel_attention.config.hidden_size)
            )
            attention_mask_sbhd = torch.ones(
                (1, 1, sequence_length, sequence_length), dtype=bool
            ).cuda()
            # thd input shape: [sequence length * batch size, 1, hidden size]
            hidden_states_sbhd = hidden_states_sbhd.cuda().bfloat16()
            hidden_states_thd = hidden_states_sbhd.transpose(0, 1).contiguous()
            hidden_states_thd = hidden_states_thd.view(
                -1, 1, self.parallel_attention.config.hidden_size
            )
            attention_mask_thd = None
            packed_seq_params = make_test_packed_seq_params(cu_seqlens=cu_seqlens)

            # fine-grained check
            query_sbhd, key_sbhd, value_sbhd, q_compressed_sbhd, kv_compressed_sbhd = (
                self.parallel_attention.get_query_key_value_tensors(
                    hidden_states_sbhd, None, None, None, None
                )
            )
            query_thd, key_thd, value_thd, q_compressed_thd, kv_compressed_thd = (
                self.parallel_attention.get_query_key_value_tensors(
                    hidden_states_thd, None, None, packed_seq_params, None
                )
            )
            _query_sbhd = query_sbhd.transpose(0, 1).contiguous().view(*query_thd.shape)
            _key_sbhd = key_sbhd.transpose(0, 1).contiguous().view(*key_thd.shape)
            _value_sbhd = value_sbhd.transpose(0, 1).contiguous().view(*value_thd.shape)
            _q_compressed_sbhd = (
                q_compressed_sbhd.transpose(0, 1).contiguous().view(*q_compressed_thd.shape)
            )
            _kv_compressed_sbhd = (
                kv_compressed_sbhd.transpose(0, 1).contiguous().view(*kv_compressed_thd.shape)
            )
            assert torch.equal(_query_sbhd, query_thd)
            assert torch.equal(_key_sbhd, key_thd)
            assert torch.equal(_value_sbhd, value_thd)
            assert torch.equal(_q_compressed_sbhd, q_compressed_thd)
            assert torch.equal(_kv_compressed_sbhd, kv_compressed_thd)

            core_attn_out_sbhd = self.parallel_attention._run_core_attention(
                query_sbhd, key_sbhd, value_sbhd, attention_mask_sbhd, packed_seq_params=None
            )
            query_thd = query_thd.squeeze(1)
            key_thd = key_thd.squeeze(1)
            value_thd = value_thd.squeeze(1)
            core_attn_out_thd = self.parallel_attention._run_core_attention(
                query_thd,
                key_thd,
                value_thd,
                attention_mask_thd,
                packed_seq_params=packed_seq_params,
            )
            core_attn_out_thd = core_attn_out_thd.reshape(core_attn_out_thd.size(0), 1, -1)
            _core_attn_out_sbhd = (
                core_attn_out_sbhd.transpose(0, 1).contiguous().view(*core_attn_out_thd.shape)
            )
            assert torch.equal(_core_attn_out_sbhd, core_attn_out_thd)

            output_sbhd, bias_sbhd = apply_module(self.parallel_attention.linear_proj)(
                core_attn_out_sbhd
            )
            output_thd, bias_thd = apply_module(self.parallel_attention.linear_proj)(
                core_attn_out_thd
            )
            _output_sbhd = output_sbhd.transpose(0, 1).contiguous().view(*output_thd.shape)
            assert torch.equal(_output_sbhd, output_thd)

            output_thd_fine_grained = output_thd
            bias_thd_fine_grained = bias_thd

            # E2E check
            # sbhd
            output_sbhd, bias_sbhd = self.parallel_attention(
                hidden_states_sbhd, attention_mask_sbhd
            )
            # thd
            output_thd, bias_thd = self.parallel_attention(
                hidden_states_thd, attention_mask_thd, packed_seq_params=packed_seq_params
            )
            _output_sbhd = output_sbhd.transpose(0, 1).contiguous().view(*output_thd.shape)
            assert torch.equal(_output_sbhd, output_thd)
            assert bias_thd.shape == bias_sbhd.shape
            assert torch.equal(bias_sbhd, bias_thd)

            assert torch.equal(output_thd, output_thd_fine_grained)
            assert torch.equal(bias_thd, bias_thd_fine_grained)

            os.environ.clear()
            os.environ.update(_environ)


@pytest.mark.experimental
@pytest.mark.skipif(
    not is_te_min_version("2.5.0", check_equality=True),
    reason="Requires TransformerEngine >= 2.5.0",
)
@pytest.mark.parametrize(
    ("rope_type", "apply_rope_fusion"),
    (('rope', False), ('rope', True), ('yarn', False), ('yarn', True)),
)
class TestContextParallelMLAAttentionPrecision:

    @pytest.fixture(scope='function', autouse=True)
    def setup_and_teardown(self, rope_type, apply_rope_fusion):
        self._environ_backup = os.environ.copy()
        os.environ['NVTE_ALLOW_NONDETERMINISTIC_ALGO'] = "0"
        self.context_parallel_size = 4
        Utils.initialize_model_parallel(1, 1, context_parallel_size=self.context_parallel_size)
        model_parallel_cuda_manual_seed(123)
        self.transformer_config = MLATransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_head_dim=128,
            v_head_dim=128,
            qk_pos_emb_head_dim=64,
            rotary_base=10000,
            original_max_position_embeddings=64,
            context_parallel_size=self.context_parallel_size,
            bf16=True,
            rope_type=rope_type,
            apply_rope_fusion=apply_rope_fusion,
            deterministic_mode=True,
            hidden_dropout=0.0,
            attention_dropout=0.0,
        )
        self.parallel_attention = MLASelfAttention(
            self.transformer_config,
            get_mla_self_attn_submodules(),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        ).bfloat16()

    def teardown_method(self, method):
        os.environ.clear()
        os.environ.update(self._environ_backup)
        Utils.destroy_model_parallel()

    def test_gpu_forward_thd_precision(self):
        if is_te_min_version("2.5.0", check_equality=True):
            # use flash attention for hopper, future may support fused attention for ampere
            _environ = os.environ.copy()
            os.environ['NVTE_FUSED_ATTN'] = "1"
            os.environ['NVTE_FLASH_ATTN'] = "0"
            atol, rtol = 3e-4, 3e-4

            self.parallel_attention.cuda().bfloat16()

            # Input shape
            sequence_length = 32
            micro_batch_size = 4
            cu_seqlens = [0, 32, 64, 96, 128]
            # sbhd input shape: [sequence length, batch size, hidden size]
            hidden_states_sbhd = torch.rand(
                (
                    sequence_length // self.context_parallel_size,
                    micro_batch_size,
                    self.parallel_attention.config.hidden_size,
                )
            )
            attention_mask_sbhd = None
            # thd input shape: [sequence length * batch size, 1, hidden size]
            hidden_states_sbhd = hidden_states_sbhd.cuda().bfloat16()
            hidden_states_thd = hidden_states_sbhd.transpose(0, 1).contiguous()
            hidden_states_thd = hidden_states_thd.view(
                -1, 1, self.parallel_attention.config.hidden_size
            )
            attention_mask_thd = None
            packed_seq_params = make_test_packed_seq_params(cu_seqlens=cu_seqlens)

            # fine-grained check
            query_sbhd, key_sbhd, value_sbhd, q_compressed_sbhd, kv_compressed_sbhd = (
                self.parallel_attention.get_query_key_value_tensors(
                    hidden_states_sbhd, None, None, None, None
                )
            )
            query_thd, key_thd, value_thd, q_compressed_thd, kv_compressed_thd = (
                self.parallel_attention.get_query_key_value_tensors(
                    hidden_states_thd, None, None, packed_seq_params, None
                )
            )
            _query_sbhd = query_sbhd.transpose(0, 1).contiguous().view(*query_thd.shape)
            _key_sbhd = key_sbhd.transpose(0, 1).contiguous().view(*key_thd.shape)
            _value_sbhd = value_sbhd.transpose(0, 1).contiguous().view(*value_thd.shape)
            _q_compressed_sbhd = (
                q_compressed_sbhd.transpose(0, 1).contiguous().view(*q_compressed_thd.shape)
            )
            _kv_compressed_sbhd = (
                kv_compressed_sbhd.transpose(0, 1).contiguous().view(*kv_compressed_thd.shape)
            )
            torch.testing.assert_close(_query_sbhd, query_thd, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(_key_sbhd, key_thd, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(_value_sbhd, value_thd, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(_q_compressed_sbhd, q_compressed_thd, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(_kv_compressed_sbhd, kv_compressed_thd, atol=1e-6, rtol=1e-6)

            core_attn_out_sbhd = self.parallel_attention._run_core_attention(
                query_sbhd, key_sbhd, value_sbhd, attention_mask_sbhd, packed_seq_params=None
            )
            query_thd = query_thd.squeeze(1)
            key_thd = key_thd.squeeze(1)
            value_thd = value_thd.squeeze(1)
            core_attn_out_thd = self.parallel_attention._run_core_attention(
                query_thd,
                key_thd,
                value_thd,
                attention_mask_thd,
                packed_seq_params=packed_seq_params,
            )
            core_attn_out_thd = core_attn_out_thd.reshape(core_attn_out_thd.size(0), 1, -1)
            _core_attn_out_sbhd = (
                core_attn_out_sbhd.transpose(0, 1).contiguous().view(*core_attn_out_thd.shape)
            )
            torch.testing.assert_close(_core_attn_out_sbhd, core_attn_out_thd, atol=atol, rtol=rtol)

            output_sbhd, bias_sbhd = apply_module(self.parallel_attention.linear_proj)(
                core_attn_out_sbhd
            )
            output_thd, bias_thd = apply_module(self.parallel_attention.linear_proj)(
                core_attn_out_thd
            )
            _output_sbhd = output_sbhd.transpose(0, 1).contiguous().view(*output_thd.shape)
            torch.testing.assert_close(_output_sbhd, output_thd, atol=atol, rtol=rtol)

            output_thd_fine_grained = output_thd
            bias_thd_fine_grained = bias_thd

            # E2E check
            # sbhd
            output_sbhd, bias_sbhd = self.parallel_attention(
                hidden_states_sbhd, attention_mask_sbhd
            )
            # thd
            output_thd, bias_thd = self.parallel_attention(
                hidden_states_thd, attention_mask_thd, packed_seq_params=packed_seq_params
            )
            _output_sbhd = output_sbhd.transpose(0, 1).contiguous().view(*output_thd.shape)
            torch.testing.assert_close(_output_sbhd, output_thd, atol=atol, rtol=rtol)
            assert bias_thd.shape == bias_sbhd.shape
            torch.testing.assert_close(bias_sbhd, bias_thd, atol=atol, rtol=rtol)

            assert torch.equal(output_thd, output_thd_fine_grained)
            assert torch.equal(bias_thd, bias_thd_fine_grained)

            os.environ.clear()
            os.environ.update(_environ)


@pytest.mark.experimental
@pytest.mark.skipif(not is_torch_min_version("2.5.0"), reason="Requires PyTorch >= 2.5.0")
class TestParallelMLAAttentionPrecisionWithRopeFusion:

    @pytest.fixture(scope='function', autouse=True)
    def setup_and_teardown(self):
        self._environ_backup = os.environ.copy()
        os.environ['NVTE_ALLOW_NONDETERMINISTIC_ALGO'] = "0"
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        self.transformer_config = MLATransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_head_dim=128,
            v_head_dim=128,
            qk_pos_emb_head_dim=64,
            rope_type="yarn",
            rotary_base=10000,
            original_max_position_embeddings=32,
            deterministic_mode=True,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            apply_rope_fusion=True,
        )
        self.parallel_attention = MLASelfAttention(
            self.transformer_config,
            get_mla_self_attn_submodules(),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

    def teardown_method(self, method):
        os.environ.clear()
        os.environ.update(self._environ_backup)
        Utils.destroy_model_parallel()

    def test_gpu_forward_thd_precision(self):
        if is_te_min_version("1.10.0"):
            # use flash attention for hopper, future may support fused attention for ampere
            _environ = os.environ.copy()
            os.environ['NVTE_FUSED_ATTN'] = "1"
            os.environ['NVTE_FLASH_ATTN'] = "0"

            config = self.parallel_attention.config

            self.parallel_attention.cuda().bfloat16()

            # Input shape
            sequence_length = 32
            micro_batch_size = 4
            cu_seqlens = [0, 32, 64, 96, 128]
            # sbhd input shape: [sequence length, batch size, hidden size]
            hidden_states_sbhd = torch.rand(
                (sequence_length, micro_batch_size, self.parallel_attention.config.hidden_size)
            )
            attention_mask_sbhd = torch.ones(
                (1, 1, sequence_length, sequence_length), dtype=bool
            ).cuda()
            # thd input shape: [sequence length * batch size, 1, hidden size]
            hidden_states_sbhd = hidden_states_sbhd.cuda().bfloat16()
            hidden_states_thd = hidden_states_sbhd.transpose(0, 1).contiguous()
            hidden_states_thd = hidden_states_thd.view(
                -1, 1, self.parallel_attention.config.hidden_size
            )
            attention_mask_thd = None
            packed_seq_params = make_test_packed_seq_params(cu_seqlens=cu_seqlens)

            # fine-grained check
            query_sbhd, key_sbhd, value_sbhd, q_compressed_sbhd, kv_compressed_sbhd = (
                self.parallel_attention.get_query_key_value_tensors(
                    hidden_states_sbhd, None, None, None, None
                )
            )
            query_thd, key_thd, value_thd, q_compressed_thd, kv_compressed_thd = (
                self.parallel_attention.get_query_key_value_tensors(
                    hidden_states_thd, None, None, packed_seq_params, None
                )
            )
            _query_sbhd = query_sbhd.transpose(0, 1).contiguous().view(*query_thd.shape)
            _key_sbhd = key_sbhd.transpose(0, 1).contiguous().view(*key_thd.shape)
            _value_sbhd = value_sbhd.transpose(0, 1).contiguous().view(*value_thd.shape)
            _q_compressed_sbhd = (
                q_compressed_sbhd.transpose(0, 1).contiguous().view(*q_compressed_thd.shape)
            )
            _kv_compressed_sbhd = (
                kv_compressed_sbhd.transpose(0, 1).contiguous().view(*kv_compressed_thd.shape)
            )
            assert torch.equal(_query_sbhd, query_thd)
            assert torch.equal(_key_sbhd, key_thd)
            assert torch.equal(_value_sbhd, value_thd)
            assert torch.equal(_q_compressed_sbhd, q_compressed_thd)
            assert torch.equal(_kv_compressed_sbhd, kv_compressed_thd)

            core_attn_out_sbhd = self.parallel_attention._run_core_attention(
                query_sbhd, key_sbhd, value_sbhd, attention_mask_sbhd, packed_seq_params=None
            )
            query_thd = query_thd.squeeze(1)
            key_thd = key_thd.squeeze(1)
            value_thd = value_thd.squeeze(1)
            core_attn_out_thd = self.parallel_attention._run_core_attention(
                query_thd,
                key_thd,
                value_thd,
                attention_mask_thd,
                packed_seq_params=packed_seq_params,
            )
            core_attn_out_thd = core_attn_out_thd.reshape(core_attn_out_thd.size(0), 1, -1)
            _core_attn_out_sbhd = (
                core_attn_out_sbhd.transpose(0, 1).contiguous().view(*core_attn_out_thd.shape)
            )
            assert torch.equal(_core_attn_out_sbhd, core_attn_out_thd)

            output_sbhd, bias_sbhd = apply_module(self.parallel_attention.linear_proj)(
                core_attn_out_sbhd
            )
            output_thd, bias_thd = apply_module(self.parallel_attention.linear_proj)(
                core_attn_out_thd
            )
            _output_sbhd = output_sbhd.transpose(0, 1).contiguous().view(*output_thd.shape)
            assert torch.equal(_output_sbhd, output_thd)

            output_thd_fine_grained = output_thd
            bias_thd_fine_grained = bias_thd

            # E2E check
            # sbhd
            output_sbhd, bias_sbhd = self.parallel_attention(
                hidden_states_sbhd, attention_mask_sbhd
            )
            # thd
            output_thd, bias_thd = self.parallel_attention(
                hidden_states_thd, attention_mask_thd, packed_seq_params=packed_seq_params
            )
            _output_sbhd = output_sbhd.transpose(0, 1).contiguous().view(*output_thd.shape)
            assert torch.equal(_output_sbhd, output_thd)
            assert bias_thd.shape == bias_sbhd.shape
            assert torch.equal(bias_sbhd, bias_thd)

            assert torch.equal(output_thd, output_thd_fine_grained)
            assert torch.equal(bias_thd, bias_thd_fine_grained)

            os.environ.clear()
            os.environ.update(_environ)


@pytest.mark.skipif(not is_te_min_version("2.9.0"), reason="QK clipping requires TE >= 2.9.0")
@pytest.mark.parametrize("rope_type", ('yarn', 'rope'))
class TestMLAClipQK:

    @pytest.fixture(scope='function', autouse=True)
    def setup_and_teardown(self, rope_type):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        self.transformer_config = MLATransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_head_dim=128,
            v_head_dim=128,
            qk_pos_emb_head_dim=64,
            rope_type=rope_type,
            rotary_base=10000,
            original_max_position_embeddings=32,
            qk_clip=True,
            qk_clip_threshold=100.0,
            qk_clip_alpha=0.5,
        )

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_clip_qk_disabled_raises_error(self):
        """Test that clip_qk raises ValueError when qk_clip is not enabled."""
        if is_te_min_version("1.10.0"):
            # Create config without qk_clip
            config = MLATransformerConfig(
                num_layers=2,
                hidden_size=12,
                num_attention_heads=4,
                use_cpu_initialization=True,
                q_lora_rank=32,
                kv_lora_rank=32,
                qk_head_dim=128,
                v_head_dim=128,
                qk_pos_emb_head_dim=64,
                rotary_base=10000,
                original_max_position_embeddings=32,
                qk_clip=False,
            )
            attention = MLASelfAttention(
                config,
                get_mla_self_attn_submodules(),
                layer_number=1,
                attn_mask_type=AttnMaskType.causal,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )

            with pytest.raises(ValueError, match="qk_clip option needs to be enabled"):
                attention.clip_qk()

    def test_clip_qk_none_logits_raises_error(self):
        """Test that clip_qk raises ValueError when current_max_attn_logits is None."""
        if is_te_min_version("1.10.0"):
            attention = MLASelfAttention(
                self.transformer_config,
                get_mla_self_attn_submodules(),
                layer_number=1,
                attn_mask_type=AttnMaskType.causal,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )

            with pytest.raises(ValueError, match="current_max_attn_logits is None"):
                attention.clip_qk()

    def test_clip_qk_below_threshold_no_update(self):
        """Test that weights are not updated when max logits are below threshold."""
        if not is_te_min_version("1.10.0"):
            pytest.skip("MLA requires TransformerEngine >= 1.10.0")

        attention = MLASelfAttention(
            self.transformer_config,
            get_mla_self_attn_submodules(),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )
        attention.cuda()

        # Save original weights
        if self.transformer_config.q_lora_rank is None:
            original_q_weight = attention.linear_q_proj.weight.data.clone()
        else:
            original_q_weight = attention.linear_q_up_proj.weight.data.clone()
        original_kv_weight = attention.linear_kv_up_proj.weight.data.clone()

        # Set current_max_attn_logits below threshold
        attention.core_attention.current_max_attn_logits = torch.tensor(
            [50.0, 60.0, 70.0, 80.0], device='cuda'
        )

        # Call clip_qk
        attention.clip_qk()

        # Weights should not be updated
        if self.transformer_config.q_lora_rank is None:
            assert torch.equal(attention.linear_q_proj.weight.data, original_q_weight)
        else:
            assert torch.equal(attention.linear_q_up_proj.weight.data, original_q_weight)
        assert torch.equal(attention.linear_kv_up_proj.weight.data, original_kv_weight)
        # current_max_attn_logits should be reset
        assert attention.core_attention.current_max_attn_logits is None

    def test_clip_qk_above_threshold_updates_weights(self):
        """Test that weights are updated when max logits exceed threshold."""
        if not is_te_min_version("1.10.0"):
            pytest.skip("MLA requires TransformerEngine >= 1.10.0")

        attention = MLASelfAttention(
            self.transformer_config,
            get_mla_self_attn_submodules(),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )
        attention.cuda()

        # Save original weights
        if self.transformer_config.q_lora_rank is None:
            original_q_weight = attention.linear_q_proj.weight.data.clone()
        else:
            original_q_weight = attention.linear_q_up_proj.weight.data.clone()
        original_kv_weight = attention.linear_kv_up_proj.weight.data.clone()

        # Set current_max_attn_logits above threshold
        attention.core_attention.current_max_attn_logits = torch.tensor(
            [150.0, 160.0, 170.0, 180.0], device='cuda'
        )

        # Call clip_qk
        attention.clip_qk()

        # Weights should be updated
        if self.transformer_config.q_lora_rank is None:
            assert not torch.equal(attention.linear_q_proj.weight.data, original_q_weight)
        else:
            assert not torch.equal(attention.linear_q_up_proj.weight.data, original_q_weight)
        assert not torch.equal(attention.linear_kv_up_proj.weight.data, original_kv_weight)
        # current_max_attn_logits should be reset
        assert attention.core_attention.current_max_attn_logits is None

    def test_clip_qk_mixed_logits(self):
        """Test clip_qk with mixed logits (some above, some below threshold)."""
        if not is_te_min_version("1.10.0"):
            pytest.skip("MLA requires TransformerEngine >= 1.10.0")

        attention = MLASelfAttention(
            self.transformer_config,
            get_mla_self_attn_submodules(),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )
        attention.cuda()

        # Save original weights
        if self.transformer_config.q_lora_rank is None:
            original_q_weight = attention.linear_q_proj.weight.data.clone()
        else:
            original_q_weight = attention.linear_q_up_proj.weight.data.clone()
        original_kv_weight = attention.linear_kv_up_proj.weight.data.clone()

        # Set mixed current_max_attn_logits (some above, some below threshold)
        attention.core_attention.current_max_attn_logits = torch.tensor(
            [80.0, 150.0, 90.0, 200.0], device='cuda'
        )

        # Call clip_qk
        attention.clip_qk()

        # Weights should be updated since at least one head exceeds threshold
        if self.transformer_config.q_lora_rank is None:
            assert not torch.equal(attention.linear_q_proj.weight.data, original_q_weight)
        else:
            assert not torch.equal(attention.linear_q_up_proj.weight.data, original_q_weight)
        assert not torch.equal(attention.linear_kv_up_proj.weight.data, original_kv_weight)
        # current_max_attn_logits should be reset
        assert attention.core_attention.current_max_attn_logits is None

    def test_clip_qk_with_absorption_raises_error(self):
        """Test that clip_qk raises ValueError when in absorption mode."""
        if not is_te_min_version("1.10.0"):
            pytest.skip("MLA requires TransformerEngine >= 1.10.0")

        # Create config with cache_mla_latents enabled
        config = MLATransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_head_dim=128,
            v_head_dim=128,
            qk_pos_emb_head_dim=64,
            rotary_base=10000,
            original_max_position_embeddings=32,
            qk_clip=True,
            qk_clip_threshold=100.0,
            qk_clip_alpha=0.5,
        )
        attention = MLASelfAttention(
            config,
            get_mla_self_attn_submodules(),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )
        attention.cuda()

        # Simulate absorption mode by setting cache_mla_latents and deleting linear_kv_up_proj
        attention.cache_mla_latents = True
        if hasattr(attention, 'linear_kv_up_proj'):
            delattr(attention, 'linear_kv_up_proj')

        # Set current_max_attn_logits
        attention.core_attention.current_max_attn_logits = torch.tensor(
            [150.0, 160.0, 170.0, 180.0], device='cuda'
        )

        with pytest.raises(
            ValueError,
            match="qk_clip is not supported when cache_mla_latents is enabled and absorption is active",
        ):
            attention.clip_qk()


@pytest.mark.experimental
@pytest.mark.parametrize(
    ("rope_type", "apply_rope_fusion"),
    [("rope", False), ("rope", True), ("yarn", False), ("yarn", True)],
)
@pytest.mark.parametrize(
    ("tp", "sp", "cp", "output_gate", "gate_granularity"),
    [
        (4, False, 1, False, "elementwise"),  # TP w/o SP
        (4, True, 1, False, "elementwise"),  # TP w/ SP
        (1, False, 4, False, "elementwise"),  # CP
        (2, False, 2, False, "elementwise"),  # CP + TP w/o SP
        (2, True, 2, False, "elementwise"),  # CP + TP w/ SP
        (4, True, 1, True, "elementwise"),  # Elementwise gate with TP + SP
        (4, True, 1, True, "headwise"),  # Headwise gate with TP + SP
        (1, False, 2, True, "elementwise"),  # Elementwise gate with CP
        (1, False, 2, True, "headwise"),  # Headwise gate with CP
    ],
)
@pytest.mark.skipif(not is_te_min_version("1.10.0"), reason="Requires TransformerEngine >= 1.10.0")
def test_parallel_multi_latent_attention_correctness(
    tmp_path_dist_ckpt,
    rope_type,
    apply_rope_fusion,
    tp,
    sp,
    cp,
    output_gate,
    gate_granularity,
    run_config,
):
    if output_gate and (rope_type != "yarn" or apply_rope_fusion):
        pytest.skip("Gated MLA parallel coverage uses one representative YARN configuration.")
    if cp > 1 and not is_te_min_version("2.5.0", check_equality=True):
        pytest.skip("MLA CP requires TransformerEngine >= 2.5.0")
    if rope_type == "yarn" and apply_rope_fusion and not is_torch_min_version("2.5.0"):
        pytest.skip("MLA yarn rope fusion requires PyTorch >= 2.5.0")
    if (
        cp > 1
        and rope_type == "yarn"
        and apply_rope_fusion
        and not is_te_min_version("2.6.0", check_equality=True)
    ):
        pytest.skip("MLA CP + yarn rope fusion requires PyTorch >= 2.6.0")

    # Non-deterministic mode has bug to be fixed with MLA
    _environ = os.environ.copy()
    os.environ['NVTE_ALLOW_NONDETERMINISTIC_ALGO'] = "1"
    os.environ['NVTE_FUSED_ATTN'] = "1"
    os.environ['NVTE_FLASH_ATTN'] = "0"

    # Constants
    seed = 123
    sequence_length = 256
    micro_batch_size = 4
    hidden_size = 128

    # Model initialization function
    def initialize_gpt_model(
        pre_process=True, post_process=True, vp_stage=None, pg_collection=None, config=None
    ):
        layer_spec = get_gpt_layer_with_transformer_engine_spec(multi_latent_attention=True)
        gpt_model = GPTModel(
            config=config,
            transformer_layer_spec=layer_spec,
            vocab_size=128,
            max_sequence_length=sequence_length,
            pre_process=pre_process,
            post_process=post_process,
            vp_stage=vp_stage,
        )
        return gpt_model

    # Initialize baseline parallel state
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=1
    )

    # Initialize input hidden states
    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed)
    input_hidden_states = (
        torch.rand((sequence_length, micro_batch_size, hidden_size))
        .cuda()
        .bfloat16()
        .requires_grad_(True)
    )

    # Initialize transformer config
    transformer_config = MLATransformerConfig(
        num_layers=1,
        hidden_size=hidden_size,
        num_attention_heads=4,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_head_dim=128,
        v_head_dim=128,
        qk_pos_emb_head_dim=64,
        rotary_base=10000,
        original_max_position_embeddings=64,
        context_parallel_size=1,
        tensor_model_parallel_size=1,
        sequence_parallel=False,
        bf16=True,
        rope_type=rope_type,
        apply_rope_fusion=apply_rope_fusion,
        attention_output_gate=output_gate,
        gated_attention_proj_granularity=gate_granularity,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )

    with TempNamedDir(tmp_path_dist_ckpt / 'test_parallel_mla', sync=True) as ckpt_dir:
        # Set argument
        mock_args = parse_args(ignore_unknown_args=True)
        mock_args.save_tokenizer_assets = False
        set_args(mock_args)

        # Initialize baseline model
        init_basic_mock_args(mock_args, 1, 1, bf16=True)
        mock_args.context_parallel_size = 1
        mock_args.sequence_parallel = 1
        gpt_model = unwrap_model(get_model(initialize_gpt_model, config=transformer_config))

        # Initialize args and save checkpoint
        init_checkpointing_mock_args(mock_args, ckpt_dir, False)
        mock_args.no_save_optim = True
        mock_args.no_save_rng = True
        mock_args.no_load_optim = True
        mock_args.no_load_rng = True
        sync_checkpoint_config(mock_args)
        save_checkpoint(10, gpt_model, None, None, 0)

        # Calculate baseline output
        attention = gpt_model[0].decoder.layers[0].self_attention
        output_hidden_states_baseline, bias_hidden_states_baseline = attention(
            input_hidden_states, attention_mask=None
        )
        output_hidden_states_baseline.sum().backward()

        # Save baseline output
        input_grad_baseline = input_hidden_states.grad.detach()
        output_hidden_states_baseline = output_hidden_states_baseline.detach()
        bias_hidden_states_baseline = bias_hidden_states_baseline.detach()

        # Initialize parallel model
        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp, pipeline_model_parallel_size=1, context_parallel_size=cp
        )
        torch.manual_seed(seed)
        model_parallel_cuda_manual_seed(seed)
        transformer_config.context_parallel_size = cp
        transformer_config.tensor_model_parallel_size = tp
        transformer_config.sequence_parallel = sp
        init_basic_mock_args(mock_args, tp, 1, bf16=True)
        mock_args.context_parallel_size = cp
        mock_args.sequence_parallel = sp
        gpt_model = unwrap_model(get_model(initialize_gpt_model, config=transformer_config))
        with mock.patch('megatron.training.checkpointing.check_checkpoint_args'):
            sync_checkpoint_config(mock_args)
            load_checkpoint(gpt_model, None, None)

        # Function to get tensor on this tp and cp rank
        cp_group = parallel_state.get_context_parallel_group()
        tp_rank = parallel_state.get_tensor_model_parallel_rank()

        def get_tensor_on_this_rank(tensor):
            if cp > 1:
                tensor = get_tensor_on_this_cp_rank(tensor, 0, cp_group)
            if tp > 1 and sp:
                sp_seg = sequence_length // tp // cp
                tensor = tensor[tp_rank * sp_seg : (tp_rank + 1) * sp_seg]
            return tensor

        # Calculate parallel model output
        input_hidden_states = get_tensor_on_this_rank(input_hidden_states)
        input_hidden_states = input_hidden_states.detach().requires_grad_(True)
        parallel_attention = gpt_model[0].decoder.layers[0].self_attention
        output_hidden_states_parallel, bias_hidden_states_parallel = parallel_attention(
            input_hidden_states, attention_mask=None
        )
        output_hidden_states_parallel.sum().backward()
        input_grad_parallel = input_hidden_states.grad.detach()

        # Check if the output is the same
        if cp:
            atol, rtol = 5e-3, 5e-3
        else:
            atol, rtol = 5e-4, 5e-4
        output_hidden_states_baseline = get_tensor_on_this_rank(output_hidden_states_baseline)
        input_grad_baseline = get_tensor_on_this_rank(input_grad_baseline)

        assert torch.all(
            ~torch.isnan(output_hidden_states_baseline)
        ), "output_hidden_states_baseline contains nan"
        assert torch.all(
            ~torch.isinf(output_hidden_states_baseline)
        ), "output_hidden_states_baseline contains inf"
        assert torch.all(
            ~torch.isnan(bias_hidden_states_baseline)
        ), "bias_hidden_states_baseline contains nan"
        assert torch.all(
            ~torch.isinf(bias_hidden_states_baseline)
        ), "bias_hidden_states_baseline contains inf"
        assert torch.all(~torch.isnan(input_grad_baseline)), "input_grad_baseline contains nan"
        assert torch.all(~torch.isinf(input_grad_baseline)), "input_grad_baseline contains inf"
        assert torch.all(
            ~torch.isnan(output_hidden_states_parallel)
        ), "output_hidden_states_parallel contains nan"
        assert torch.all(
            ~torch.isinf(output_hidden_states_parallel)
        ), "output_hidden_states_parallel contains inf"
        assert torch.all(
            ~torch.isnan(bias_hidden_states_parallel)
        ), "bias_hidden_states_parallel contains nan"
        assert torch.all(
            ~torch.isinf(bias_hidden_states_parallel)
        ), "bias_hidden_states_parallel contains inf"
        assert torch.all(~torch.isnan(input_grad_parallel)), "input_grad_parallel contains nan"
        assert torch.all(~torch.isinf(input_grad_parallel)), "input_grad_parallel contains inf"

        torch.testing.assert_close(
            output_hidden_states_baseline,
            output_hidden_states_parallel,
            atol=atol,
            rtol=rtol,
            msg=lambda msg: f"Mismatch in output_hidden_states: {msg}",
        )
        torch.testing.assert_close(
            bias_hidden_states_baseline,
            bias_hidden_states_parallel,
            atol=atol,
            rtol=rtol,
            msg=lambda msg: f"Mismatch in bias_hidden_states: {msg}",
        )
        torch.testing.assert_close(
            input_grad_baseline,
            input_grad_parallel,
            atol=atol,
            rtol=rtol,
            msg=lambda msg: f"Mismatch in input_grad: {msg}",
        )

        Utils.destroy_model_parallel()

    os.environ.clear()
    os.environ.update(_environ)


@pytest.mark.parametrize("mla_down_proj_fusion", [False, True])
def test_moe_pre_mlp_layernorm_has_residual(mla_down_proj_fusion):
    """The MoE pre-MLP norm of both MLA specs declares its residual, so that
    ``fused_residual_rmsnorm`` fuses the residual-gradient add into the norm backward."""
    submodules = get_gpt_layer_with_transformer_engine_submodules(
        num_experts=8,
        moe_grouped_gemm=True,
        multi_latent_attention=True,
        mla_down_proj_fusion=mla_down_proj_fusion,
    )
    assert submodules.pre_mlp_layernorm is backend.layer_norm(has_residual=True)


@pytest.mark.skipif(not is_te_min_version("1.13.0"), reason="Requires TE >= 1.13.0")
class TestFusedMLAPreMLPResidualNorm:
    """``fused_residual_rmsnorm`` on a MoE layer built from the ``mla_down_proj_fusion`` spec."""

    @pytest.fixture(scope='function', autouse=True)
    def setup_and_teardown(self):
        Utils.initialize_model_parallel(1, 1)
        yield
        Utils.destroy_model_parallel()

    @staticmethod
    def _build_layer(fused_residual_rmsnorm):
        model_parallel_cuda_manual_seed(123)
        config = MLATransformerConfig(
            num_layers=1,
            hidden_size=256,
            num_attention_heads=4,
            q_lora_rank=64,
            kv_lora_rank=64,
            qk_head_dim=128,
            v_head_dim=128,
            qk_pos_emb_head_dim=64,
            rope_type="rope",
            rotary_base=10000,
            original_max_position_embeddings=32,
            normalization="RMSNorm",
            fused_residual_rmsnorm=fused_residual_rmsnorm,
            mla_down_proj_fusion=True,
            num_moe_experts=4,
            moe_router_topk=2,
            moe_ffn_hidden_size=256,
            moe_token_dispatcher_type="alltoall",
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            bf16=True,
            params_dtype=torch.bfloat16,
        )
        submodules = get_gpt_layer_with_transformer_engine_submodules(
            num_experts=config.num_moe_experts,
            multi_latent_attention=True,
            mla_down_proj_fusion=True,
        )
        return TransformerLayer(config, submodules).cuda()

    @staticmethod
    def _assert_close_up_to_rounding(actual, expected, name):
        error = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert error < 1e-2, f"{name}: relative error {error.item():.2e}"

    def test_fused_residual_norm_matches_unfused(self):
        """Fusing the residual-gradient add into the norm backward keeps the forward bitwise and
        the gradients equal up to the rounding of that add."""
        reference = self._build_layer(fused_residual_rmsnorm=False)
        fused = self._build_layer(fused_residual_rmsnorm=True)
        fused.load_state_dict(reference.state_dict())
        assert not reference.pre_mlp_layernorm.returns_residual
        assert fused.pre_mlp_layernorm.returns_residual

        seq_len, batch, hidden_size = 64, 2, reference.config.hidden_size
        torch.manual_seed(0)
        hidden_states = torch.randn(
            seq_len, batch, hidden_size, device="cuda", dtype=torch.bfloat16
        )
        output_grad = torch.randn_like(hidden_states)
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device="cuda")

        results = []
        for layer in (reference, fused):
            layer_input = hidden_states.clone().requires_grad_(True)
            output, _ = layer(layer_input, attention_mask=attention_mask)
            output.backward(output_grad)
            grads = {
                name: param.grad
                for name, param in layer.named_parameters()
                if param.grad is not None
            }
            results.append((output.detach(), layer_input.grad, grads))
        (ref_output, ref_input_grad, ref_grads), (output, input_grad, grads) = results

        torch.testing.assert_close(output, ref_output, rtol=0, atol=0)
        # The MoE backward runs before the residual-gradient add, so its gradients are unchanged.
        # The gradients that flow through the add differ only by its bf16 rounding.
        assert grads.keys() == ref_grads.keys()
        for name, ref_grad in ref_grads.items():
            if name.startswith("mlp."):
                torch.testing.assert_close(grads[name], ref_grad, rtol=0, atol=0)
            else:
                self._assert_close_up_to_rounding(grads[name], ref_grad, name)
        self._assert_close_up_to_rounding(input_grad, ref_input_grad, "input")


class TestMLAUpProjectionInput:

    @pytest.fixture(scope='function', autouse=True)
    def setup_and_teardown(self):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        yield
        Utils.destroy_model_parallel()

    def test_local_up_projection_reads_the_slice_without_a_copy(self):
        """Only Transformer Engine projections get the vectorized copy; a local (non-TE)
        up-projection receives the row-strided kv slice of the down-projection output as it is."""
        config = MLATransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_head_dim=128,
            v_head_dim=128,
            qk_pos_emb_head_dim=64,
            rope_type="rope",
            rotary_base=10000,
        )
        submodules = get_gpt_layer_with_transformer_engine_submodules(
            multi_latent_attention=True
        ).self_attention.submodules
        submodules.linear_q_up_proj = ColumnParallelLinear
        submodules.linear_kv_up_proj = ColumnParallelLinear
        attention = MLASelfAttention(
            config,
            submodules,
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        ).cuda()
        seq_len, batch = 32, 2
        hidden_states = torch.randn(seq_len, batch, config.hidden_size, device="cuda")
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device="cuda")
        received = []
        hook = attention.linear_kv_up_proj.register_forward_pre_hook(
            lambda module, args: received.append(args[0])
        )
        with mock.patch.object(
            mla_module, "contiguous_rows", wraps=mla_module.contiguous_rows
        ) as copy:
            attention(hidden_states, attention_mask)
        hook.remove()
        assert copy.call_count == 0
        assert len(received) == 1 and not received[0].is_contiguous()


@pytest.mark.parametrize("rope_type", ('yarn', 'rope'))
class TestFusedMLASelfAttention:

    @pytest.fixture(scope='function', autouse=True)
    def setup_and_teardown(self, rope_type):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        self.transformer_config = MLATransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_head_dim=128,
            v_head_dim=128,
            qk_pos_emb_head_dim=64,
            rope_type=rope_type,
            rotary_base=10000,
            original_max_position_embeddings=32,
        )
        self.fused_attention = FusedMLASelfAttention(
            self.transformer_config,
            get_fused_mla_submodules(),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_constructor(self):
        assert isinstance(self.fused_attention, FusedMLASelfAttention)
        assert isinstance(self.fused_attention, MLASelfAttention)
        assert self.fused_attention.layer_number == 1
        assert hasattr(self.fused_attention, 'linear_qkv_down_proj')

    def test_attention_latent_norm_epsilon_on_fused_projections(self):
        config = MLATransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_head_dim=128,
            v_head_dim=128,
            qk_pos_emb_head_dim=64,
            qk_layernorm=True,
            layernorm_epsilon=1.0e-5,
            attention_latent_norm_epsilon=1.0e-6,
        )
        attention = FusedMLASelfAttention(
            config,
            get_fused_mla_submodules(qk_layernorm=True),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
        )

        assert attention.linear_q_up_proj.eps == pytest.approx(1.0e-6)
        assert attention.linear_kv_up_proj.eps == pytest.approx(1.0e-6)

    def test_up_projection_inputs_copied_as_contiguous_rows(self):
        config = self.transformer_config
        self.fused_attention.cuda()
        seq_len, batch = 32, 2
        hidden_states = torch.randn(seq_len, batch, config.hidden_size, device="cuda")
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device="cuda")
        with mock.patch.object(
            mla_module, "contiguous_rows", wraps=mla_module.contiguous_rows
        ) as copy:
            self.fused_attention(hidden_states, attention_mask)
        # The q and kv slices of the fused down-projection output take the vectorized copy.
        assert copy.call_count == 2
        assert not any(call.args[0].is_contiguous() for call in copy.call_args_list)

    def test_fused_weight_shape(self):
        config = self.transformer_config
        expected_out = config.q_lora_rank + config.kv_lora_rank + config.qk_pos_emb_head_dim
        weight = self.fused_attention.linear_qkv_down_proj.weight
        assert weight.shape[0] == expected_out
        assert weight.shape[1] == config.hidden_size

    def test_qkv_down_projection_split(self):
        if not is_te_min_version("1.10.0"):
            pytest.skip("Requires TE >= 1.10.0")
        config = self.transformer_config
        self.fused_attention.cuda()

        seq_len, batch = 16, 2
        hidden = torch.randn(seq_len, batch, config.hidden_size).cuda()
        q_compressed, kv_combined = self.fused_attention._qkv_down_projection(hidden)

        assert q_compressed.shape == (seq_len, batch, config.q_lora_rank)
        assert kv_combined.shape == (
            seq_len,
            batch,
            config.kv_lora_rank + config.qk_pos_emb_head_dim,
        )

    def test_gpu_forward(self):
        if not is_te_min_version("1.10.0"):
            pytest.skip("Requires TE >= 1.10.0")

        config = self.fused_attention.config
        sequence_length = 32
        micro_batch_size = 2

        self.fused_attention.cuda()

        hidden_states = torch.ones((sequence_length, micro_batch_size, config.hidden_size)).cuda()
        attention_mask = torch.ones((1, 1, sequence_length, sequence_length), dtype=bool).cuda()

        output, bias = self.fused_attention(hidden_states, attention_mask)

        assert output.shape[0] == sequence_length
        assert output.shape[1] == micro_batch_size
        assert output.shape[2] == config.hidden_size
        assert bias.shape[0] == config.hidden_size

    def test_gpu_forward_bf16(self):
        if not is_te_min_version("1.10.0"):
            pytest.skip("Requires TE >= 1.10.0")

        config = self.fused_attention.config
        sequence_length = 32
        micro_batch_size = 2

        self.fused_attention.cuda().bfloat16()

        hidden_states = (
            torch.ones((sequence_length, micro_batch_size, config.hidden_size)).cuda().bfloat16()
        )
        attention_mask = torch.ones((1, 1, sequence_length, sequence_length), dtype=bool).cuda()

        output, bias = self.fused_attention(hidden_states, attention_mask)

        assert output.shape[0] == sequence_length
        assert output.shape[1] == micro_batch_size
        assert output.shape[2] == config.hidden_size
        assert output.dtype == torch.bfloat16


class TestFusedMLAGradientFlow:

    @pytest.fixture(scope='function', autouse=True)
    def setup_and_teardown(self):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        self.transformer_config = MLATransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_head_dim=128,
            v_head_dim=128,
            qk_pos_emb_head_dim=64,
            rope_type="rope",
            rotary_base=10000,
            original_max_position_embeddings=32,
        )

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_backward_pass(self):
        if not is_te_min_version("1.10.0"):
            pytest.skip("Requires TE >= 1.10.0")

        config = self.transformer_config
        fused = FusedMLASelfAttention(
            config,
            get_fused_mla_submodules(),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )
        fused.cuda()

        seq_len, batch = 32, 2
        hidden_states = torch.randn(
            seq_len, batch, config.hidden_size, device='cuda', requires_grad=True
        )
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device='cuda')

        output, bias = fused(hidden_states, attention_mask)
        loss = output.sum()
        loss.backward()

        assert fused.linear_qkv_down_proj.weight.grad is not None
        assert (
            fused.linear_qkv_down_proj.weight.grad.shape == fused.linear_qkv_down_proj.weight.shape
        )
        assert hidden_states.grad is not None


def test_fused_mla_training_hooks_use_fused_down_projection(monkeypatch):
    """Training hooks should use fused q/kv down projection attributes."""

    class LinearWithDelayedWgrad:
        def __init__(self, name):
            self.name = name

        def backward_dw(self):
            calls.append(self.name)

    calls = []
    fused = FusedMLASelfAttention.__new__(FusedMLASelfAttention)
    fused.linear_kv_up_proj = LinearWithDelayedWgrad("kv_up")
    fused.linear_qkv_down_proj = LinearWithDelayedWgrad("qkv_down")
    fused.linear_q_up_proj = LinearWithDelayedWgrad("q_up")
    fused.linear_proj = LinearWithDelayedWgrad("out")

    fused.backward_dw()

    assert calls == ["kv_up", "qkv_down", "q_up", "out"]

    saved_inputs = []
    mla_module = __import__(FusedMLASelfAttention.__module__, fromlist=["set_save_original_input"])
    monkeypatch.setattr(mla_module, "set_save_original_input", saved_inputs.append)

    fused.set_for_recompute_input_layernorm()

    assert saved_inputs == [fused.linear_qkv_down_proj]


class TestFusedMLALoadFromStateDict:

    @pytest.fixture(scope='function', autouse=True)
    def setup_and_teardown(self):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        self.transformer_config = MLATransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_head_dim=128,
            v_head_dim=128,
            qk_pos_emb_head_dim=64,
            rope_type="rope",
            rotary_base=10000,
            original_max_position_embeddings=32,
        )

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_load_unfused_state_dict(self):
        if not is_te_min_version("1.10.0"):
            pytest.skip("Requires TE >= 1.10.0")

        unfused = MLASelfAttention(
            self.transformer_config,
            get_mla_self_attn_submodules(),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )
        fused = FusedMLASelfAttention(
            self.transformer_config,
            get_fused_mla_submodules(),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

        unfused_sd = unfused.state_dict()

        q_down_keys = [k for k in unfused_sd if 'linear_q_down_proj' in k]
        kv_down_keys = [k for k in unfused_sd if 'linear_kv_down_proj' in k]
        assert len(q_down_keys) > 0, "Expected q_down_proj keys in unfused state dict"
        assert len(kv_down_keys) > 0, "Expected kv_down_proj keys in unfused state dict"

        fused.load_state_dict(unfused_sd, strict=False)

        config = self.transformer_config
        expected_out = config.q_lora_rank + config.kv_lora_rank + config.qk_pos_emb_head_dim
        assert fused.linear_qkv_down_proj.weight.shape[0] == expected_out

        q_w = unfused_sd['linear_q_down_proj.weight']
        kv_w = unfused_sd['linear_kv_down_proj.weight']
        expected_fused = torch.cat([q_w, kv_w], dim=0)
        torch.testing.assert_close(fused.linear_qkv_down_proj.weight.data, expected_fused)

    def test_sharded_state_dict_splits_back(self):
        if not is_te_min_version("1.10.0"):
            pytest.skip("Requires TE >= 1.10.0")

        fused = FusedMLASelfAttention(
            self.transformer_config,
            get_fused_mla_submodules(),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

        sharded_sd = fused.sharded_state_dict(prefix="")
        assert any(
            'linear_q_down_proj.weight' in k for k in sharded_sd
        ), f"Expected linear_q_down_proj.weight in sharded state dict, got keys: {list(sharded_sd.keys())}"
        assert any(
            'linear_kv_down_proj.weight' in k for k in sharded_sd
        ), f"Expected linear_kv_down_proj.weight in sharded state dict, got keys: {list(sharded_sd.keys())}"
        assert not any(
            'linear_qkv_down_proj.weight' in k for k in sharded_sd
        ), f"Unexpected linear_qkv_down_proj.weight in sharded state dict"


class TestFusedMLARequiresQLora:

    @pytest.fixture(scope='function', autouse=True)
    def setup_and_teardown(self):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_raises_without_q_lora_rank(self):
        config = MLATransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            q_lora_rank=None,
            kv_lora_rank=32,
            qk_head_dim=128,
            v_head_dim=128,
            qk_pos_emb_head_dim=64,
            rope_type="rope",
            rotary_base=10000,
            original_max_position_embeddings=32,
        )
        with pytest.raises(AssertionError, match="q_lora_rank"):
            FusedMLASelfAttention(
                config,
                get_fused_mla_submodules(),
                layer_number=1,
                attn_mask_type=AttnMaskType.causal,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_partial_rope_does_not_dispatch_fused_q_up_projection(monkeypatch):
    """Even an eligible Q-up projection must fall back when no fused RoPE tables exist."""
    from types import SimpleNamespace

    Utils.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
    try:
        model_parallel_cuda_manual_seed(123)
        config = MLATransformerConfig(
            num_layers=1,
            hidden_size=128,
            num_attention_heads=4,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_head_dim=64,
            qk_pos_emb_head_dim=32,
            v_head_dim=64,
            qk_layernorm=True,
            rope_type="rope",
            rotary_percent=0.5,
            apply_rope_fusion=True,
            use_cpu_initialization=True,
            bf16=True,
            params_dtype=torch.bfloat16,
        )
        attention = (
            MLASelfAttention(
                config,
                get_mla_self_attn_submodules(qk_layernorm=True),
                layer_number=1,
                attn_mask_type=AttnMaskType.causal,
            )
            .cuda()
            .bfloat16()
        )
        # This is a negative dispatch check, not a claim that H100 runs the SM100 kernel.
        attention._use_fused_q_uproj = True
        monkeypatch.setattr(
            mla_module,
            "FusedMLAQUpProjFunction",
            SimpleNamespace(apply=lambda *_: pytest.fail("partial RoPE must not use fused Q-up")),
        )
        hidden = torch.randn(16, 1, 128, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        query, key, value, _, _ = attention.get_query_key_value_tensors(hidden)
        assert all(torch.isfinite(tensor).all() for tensor in (query, key, value))
        (query.float().sum() + key.float().sum() + value.float().sum()).backward()
        assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(
    get_device_arch_version() < 10,
    reason="Fused MLA Q up-projection requires Blackwell architecture",
)
class TestFusedMLAQUpProjIntegration:
    """Exercise Megatron MLA forward/backward through TE's fused Q projection."""

    @pytest.fixture(scope='function', autouse=True)
    def setup_and_teardown(self):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        yield
        Utils.destroy_model_parallel()

    def test_fused_vs_unfused_q_forward(self):
        """MXFP8 Q from the cuDNN fused kernel matches unfused MXFP8 GEMM + Triton-RoPE + quantize.

        Runs the same inputs through:
          Fused:   FusedMLAQUpProjRopeQuant (cuDNN MXFP8 GEMM+RoPE+quant in one kernel)
          Unfused: TE general_gemm MXFP8 GEMM (layout="TN", same as TE Linear forward)
                   + fused_apply_mla_rope_for_q (Megatron Triton RoPE)
                   + mxfp8_quantize_only (same quantizer used for K/V in the attention block)

        Both the rowwise Q (used in QK^T) and columnwise Q (used in dK GEMM in the attention
        backward) are compared, since a bug in the columnwise output would silently degrade
        K-path gradients without any other test catching it.
        """
        fused_q_up_proj = mla_module.FusedMLAQUpProjRopeQuant
        if fused_q_up_proj is None or not fused_q_up_proj.is_supported():
            pytest.skip("Fused MLA Q up-projection requires SM100+ and cuDNN frontend 1.27+")
        if mla_module.fused_apply_mla_rope_for_q is None:
            pytest.skip("fused_apply_mla_rope_for_q not available")

        import transformer_engine_torch as tex
        from transformer_engine.pytorch.attention.dot_product_attention.utils import (
            mxfp8_quantize_only,
        )
        from transformer_engine.pytorch.cpp_extensions import general_gemm as _te_general_gemm
        from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer, MXFP8Tensor

        fused_apply_rope = mla_module.fused_apply_mla_rope_for_q

        # DSv3 671B dims
        S, B = 256, 1
        NH = 128
        QK_HEAD_DIM = 128  # NOPE head dim
        QK_ROPE_DIM = 64  # ROPE head dim
        Q_HEAD_DIM = QK_HEAD_DIM + QK_ROPE_DIM  # 192
        Q_LORA_RANK = 1536
        PROJ_DIM = NH * Q_HEAD_DIM  # 24576
        BLOCK = 32
        E8M0_BIAS = 127
        device = torch.device("cuda")

        torch.manual_seed(42)
        torch.cuda.manual_seed(42)

        x = torch.randn(S * B, Q_LORA_RANK, dtype=torch.bfloat16, device=device)
        w_bf16 = torch.randn(PROJ_DIM, Q_LORA_RANK, dtype=torch.bfloat16, device=device)
        w_mxfp8 = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=False)(
            w_bf16
        )
        x_fused_mxfp8 = MXFP8Quantizer(
            fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=True
        )(x)

        # cos/sin in (tokens, QK_ROPE_DIM) — the format both paths expect.
        # Asymmetric halves (left ≠ right) to expose any half-swapping bugs.
        inv_freq = 1.0 / (
            10000
            ** (torch.arange(0, QK_ROPE_DIM, 2, dtype=torch.float32, device=device) / QK_ROPE_DIM)
        )
        t = torch.arange(S, dtype=torch.float32, device=device)
        freqs = torch.cat([torch.outer(t, inv_freq), torch.outer(t, inv_freq * 0.5)], dim=-1)
        cos_flat = freqs.cos().to(torch.bfloat16)  # (S, 64)
        sin_flat = freqs.sin().to(torch.bfloat16)  # (S, 64)

        # ── Fused path ──────────────────────────────────────────────────────────────
        query_fused, _ = fused_q_up_proj.run(x_fused_mxfp8, w_mxfp8, cos_flat, sin_flat, S, B)

        # ── Unfused path ─────────────────────────────────────────────────────────────
        # Step 1: MXFP8 GEMM.  Same as TE Linear's forward under fp8_autocast.
        # layout="TN": A=weight is transposed (transa=True), B=input is not (transb=False).
        # Both are unwrapped from their rowwise MXFP8 data before the cuBLAS call.
        x_mxfp8 = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=False)(x)
        q_linear_out = _te_general_gemm(
            w_mxfp8,  # A = weight (PROJ_DIM, Q_LORA_RANK), transposed in GEMM → Q_LORA_RANK rows
            x_mxfp8,  # B = input  (S*B,       Q_LORA_RANK), not transposed
            layout="TN",
            out_dtype=torch.bfloat16,
        )[0].view(
            S, B, NH, Q_HEAD_DIM
        )  # → (S*B, PROJ_DIM) then reshape

        # Step 2: RoPE.  fused_apply_mla_rope_for_q expects (S, B, NH, Q_HEAD_DIM) when
        # cu_seqlens_q=None, and cos/sin as (tokens, QK_ROPE_DIM).
        query_bf16 = fused_apply_rope(
            q_linear_out,
            cos_flat,
            sin_flat,
            QK_HEAD_DIM,
            QK_ROPE_DIM,
            None,  # cu_seqlens_q
            0,  # cp_rank
            1,  # cp_size
        )  # → (S, B, NH, Q_HEAD_DIM) bf16

        # Step 3: Quantize.  Same quantizer + format as _QuantizeKVForFusedAttn uses for K/V.
        q_quantizer = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
        (query_unfused,) = mxfp8_quantize_only([(query_bf16.contiguous(), q_quantizer)], "sbhd")

        # ── Compare ───────────────────────────────────────────────────────────────────
        # Compare MXFP8 Q from both paths directly.  Each path applies E4M3 quantization
        # (≤6.25% relative error) on top of a GEMM that may differ by ~2% between the
        # cuDNN and cuBLAS accumulators, giving a worst-case combined rtol of ~0.14.
        # Use the combined rtol=0.14 bound; exceeding it would indicate a systematic
        # bias beyond normal FP8 quantization noise.
        def _deq_row(t: MXFP8Tensor) -> torch.Tensor:
            tokens = S * B
            q_2d = MXFP8Tensor(
                shape=(tokens, PROJ_DIM),
                dtype=torch.bfloat16,
                rowwise_data=t._rowwise_data.view(tokens, PROJ_DIM),
                rowwise_scale_inv=t._rowwise_scale_inv.view(tokens, PROJ_DIM // BLOCK),
                columnwise_data=None,
                columnwise_scale_inv=None,
                quantizer=t._quantizer,
                requires_grad=False,
                fp8_dtype=t._fp8_dtype,
                with_gemm_swizzled_scales=False,
            )
            return q_2d.dequantize().to(torch.bfloat16).view(S, B, NH, Q_HEAD_DIM)

        def _deq_col(t: MXFP8Tensor) -> torch.Tensor:
            tokens = S * B
            fp8_col = t._columnwise_data.view(tokens, NH, Q_HEAD_DIM)
            scale_col = t._columnwise_scale_inv.view(tokens // BLOCK, NH, Q_HEAD_DIM)
            inv = torch.pow(2.0, scale_col.to(torch.float32) - E8M0_BIAS).unsqueeze(1)
            # TE's C++ quantizer stores _columnwise_data as uint8 (raw E4M3 bit patterns).
            # The cuDNN kernel returns out_fp8_col as float8_e4m3fn.
            # Either way, reinterpret the bits as float8_e4m3fn before converting to float32.
            if fp8_col.dtype == torch.uint8:
                fp8_col = fp8_col.view(torch.float8_e4m3fn)
            return (
                fp8_col.to(torch.float32)
                .view(tokens // BLOCK, BLOCK, NH, Q_HEAD_DIM)
                .mul_(inv)
                .reshape(S, B, NH, Q_HEAD_DIM)
                .to(torch.bfloat16)
            )

        torch.testing.assert_close(
            _deq_row(query_fused), _deq_row(query_unfused), atol=1.0, rtol=0.14
        )
        torch.testing.assert_close(
            _deq_col(query_fused), _deq_col(query_unfused), atol=1.0, rtol=0.14
        )

    def test_end_to_end_backward_uses_te_autograd(self, monkeypatch):
        with mock.patch.dict(
            os.environ,
            {"NVTE_FUSED_ATTN": "1", "NVTE_FLASH_ATTN": "0", "NVTE_FUSED_MLA_Q_UPROJ": "1"},
            clear=False,
        ):
            fused_uproj = mla_module.FusedMLAQUpProjRopeQuant
            if fused_uproj is None or not fused_uproj.is_supported():
                pytest.skip("Fused MLA Q up-projection requires SM100+ and cuDNN frontend 1.27+")

            config = MLATransformerConfig(
                num_layers=2,
                hidden_size=256,
                num_attention_heads=128,
                attention_dropout=0.0,
                use_cpu_initialization=True,
                qk_layernorm=True,
                fp8="hybrid",
                fp8_recipe="mxfp8",
                fp8_dot_product_attention=True,
                q_lora_rank=1536,
                kv_lora_rank=32,
                qk_head_dim=128,
                v_head_dim=128,
                qk_pos_emb_head_dim=64,
                rope_type="yarn",
                rotary_base=10000,
                original_max_position_embeddings=256,
                apply_rope_fusion=True,
                use_fused_mla_q_uproj=True,
                layernorm_epsilon=1.0e-5,
                attention_latent_norm_epsilon=1.0e-6,
            )
            attention = (
                MLASelfAttention(
                    config,
                    get_mla_self_attn_submodules(),
                    layer_number=1,
                    attn_mask_type=AttnMaskType.causal,
                    pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
                )
                .cuda()
                .bfloat16()
            )

            assert attention._use_fused_q_uproj
            assert (
                mla_module.FusedMLAQUpProjFunction.__module__
                == "transformer_engine.pytorch.attention.fused_mla_q_uproj"
            )
            original_apply = mla_module.FusedMLAQUpProjFunction.apply
            seen_epsilons = []

            def record_apply(*args):
                seen_epsilons.append(args[15])
                return original_apply(*args)

            monkeypatch.setattr(mla_module.FusedMLAQUpProjFunction, "apply", record_apply)

            hidden_states = torch.randn(
                256, 1, config.hidden_size, dtype=torch.bfloat16, device="cuda", requires_grad=True
            )
            with get_fp8_context(config):
                output, _ = attention(hidden_states, None)
            output.float().square().mean().backward()
            assert seen_epsilons and all(eps == 1.0e-6 for eps in seen_epsilons)

            for grad in (
                hidden_states.grad,
                attention.linear_q_up_proj.weight.grad,
                attention.linear_q_up_proj.layer_norm_weight.grad,
            ):
                assert grad is not None
                assert torch.isfinite(grad).all()
                assert torch.count_nonzero(grad) > 0


# The unabsorbed latent-cache path pages 64-token KV blocks, which FlashAttention 2 cannot read,
# and batch-invariant mode pins FlashAttention 3 or 4 to one KV split.
_LATENT_CACHE_FLASH_ATTENTION_VERSION = (
    4 if attention_module.HAVE_FA4 else 3 if attention_module.HAVE_FA3 else None
)


_FLASH_MLA_DECODE_PROBE = """
import sys

import torch
from flash_mla import flash_mla_with_kvcache, get_mla_metadata

torch.cuda.set_device(int(sys.argv[1]))
q = torch.zeros(1, 1, 16, 576, device="cuda", dtype=torch.bfloat16)
kv_cache = torch.zeros(1, 64, 1, 576, device="cuda", dtype=torch.bfloat16)
cache_seqlens = torch.ones(1, device="cuda", dtype=torch.int32)
block_table = torch.zeros(1, 1, device="cuda", dtype=torch.int32)
metadata, num_splits = get_mla_metadata(cache_seqlens, 16, 1)
flash_mla_with_kvcache(q, kv_cache, block_table, cache_seqlens, 512, metadata, num_splits)
torch.cuda.synchronize()
"""


@functools.cache
def _flash_mla_decode_probe():
    """The process probing FlashMLA's dense decode kernel, started once, or None where the kernel
    can't run. It needs SM90 and a FlashMLA build with its SM90 kernels. A build without them
    exits the process at the first launch, so the kernel is probed in a subprocess."""
    if not (attention_module.HAVE_FMLA and torch.cuda.get_device_capability() == (9, 0)):
        return None
    return subprocess.Popen(
        [sys.executable, "-c", _FLASH_MLA_DECODE_PROBE, str(torch.cuda.current_device())],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _flash_mla_decode_runs() -> bool:
    """Whether FlashMLA's dense decode kernel runs here."""
    probe = _flash_mla_decode_probe()
    return probe is not None and probe.wait(timeout=600) == 0


@pytest.mark.skipif(
    _LATENT_CACHE_FLASH_ATTENTION_VERSION is None, reason="requires FlashAttention 3 or 4"
)
class TestMLALatentCacheDecode:
    """Decode steps of an MLA layer of the hybrid inference spec that caches latents, run with a
    real dynamic context and real attention kernels."""

    prompt_len = 100

    @pytest.fixture(scope="class", autouse=True)
    def flash_mla_probe_and_groups(self):
        """Start the FlashMLA probe with the class, so it runs while the first tests compile
        FlashAttention 4's kernels rather than after them, and set up model parallelism once:
        tearing down groups whose NCCL communicators ran costs about 0.35 s each time."""
        probe = _flash_mla_decode_probe()
        Utils.initialize_model_parallel(1, 1)
        yield
        Utils.destroy_model_parallel()
        if probe is not None:
            probe.wait(timeout=600)

    @pytest.fixture(autouse=True)
    def seed(self):
        model_parallel_cuda_manual_seed(123)

    @staticmethod
    def _attention(**overrides):
        """An MLA layer with FlashMLA's latent sizes (512 + 64 RoPE, 16 heads)."""
        kwargs = dict(
            num_layers=1,
            hidden_size=512,
            num_attention_heads=16,
            q_lora_rank=128,
            kv_lora_rank=512,
            qk_head_dim=64,
            qk_pos_emb_head_dim=64,
            v_head_dim=128,
            qk_layernorm=True,
            normalization="RMSNorm",
            add_bias_linear=False,
            transformer_impl="inference_optimized",
            rope_type="rope",
            bf16=True,
            params_dtype=torch.bfloat16,
            # prepare_for_absorption builds TE modules mid-forward on the init device.
            use_cpu_initialization=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            cache_mla_latents=True,
            flash_attention_version=_LATENT_CACHE_FLASH_ATTENTION_VERSION,
        )
        kwargs.update(overrides)
        config = MLATransformerConfig(**kwargs)
        spec = hybrid_inference_stack_spec.submodules.mla_layer.submodules.self_attention
        attention = build_module(spec, config=config, layer_number=1, pp_layer_offset=0)
        return attention.cuda().eval()

    @staticmethod
    def _context(config):
        return DynamicInferenceContext(
            model_config=config,
            inference_config=InferenceConfig(
                max_sequence_length=256,
                buffer_size_gb=0.02,
                paused_buffer_size_gb=0.002,
                block_size_tokens=64,  # required with cache_mla_latents
                max_tokens=1024,
                max_requests=40,
                num_cuda_graphs=None,
                use_flashinfer_fused_rope=False,
                unified_memory_level=0,
            ),
        )

    @staticmethod
    def _add_request(context, request_id, prompt_len):
        context.add_request(
            DynamicInferenceRequest(
                request_id=request_id,
                prompt_tokens=torch.arange(1, prompt_len + 1, device="cpu"),
                sampling_params=SamplingParams(num_tokens_to_generate=4, termination_id=-1),
            )
        )

    @staticmethod
    def _step(attention, context, inputs):
        """Run one step. Each request in ``inputs`` feeds those hidden states, the others random
        ones. Returns each request's output rows and whether the step was decode-only."""
        context.initialize_attention_state()
        hidden_size = attention.config.hidden_size
        hidden_states = torch.zeros(
            context.padded_active_token_count, 1, hidden_size, device="cuda", dtype=torch.bfloat16
        )
        rows, start = {}, 0
        for index in range(context.paused_request_count, context.total_request_count):
            request_id = int(context.request_ids[index])
            length = int(context.request_query_lengths[index])
            offset = int(context.request_kv_length_offsets[index])
            rows[request_id] = slice(start, start + length)
            # Tokens are laid out request by request, in request order.
            positions = context.token_to_position_in_request[start : start + length]
            assert positions.tolist() == list(range(offset, offset + length)), "token layout"
            if request_id in inputs:
                hidden_states[rows[request_id], 0] = inputs[request_id]
            else:
                hidden_states[rows[request_id], 0] = torch.randn(
                    length, hidden_size, device="cuda", dtype=torch.bfloat16
                )
            start += length
        with torch.no_grad(), InferenceMode.active():
            output, _ = attention(hidden_states, attention_mask=None, inference_context=context)
        outputs = {request_id: output[span, 0].clone() for request_id, span in rows.items()}
        return outputs, context.is_decode_only()

    def _inputs(self, hidden_size):
        """Request 0's prompt and first decode token hidden states."""
        generator = torch.Generator(device="cuda").manual_seed(7)
        hidden_states = torch.randn(
            self.prompt_len + 1, hidden_size, device="cuda", generator=generator
        ).to(torch.bfloat16)
        return {"prompt": hidden_states[:-1], "token": hidden_states[-1:]}

    def _decode(self, attention, inputs, num_cobatched=0, cobatched_prefill=False):
        """Request 0's output for its first decode token. The request is prefilled, then decoded
        alone, next to ``num_cobatched`` other decoding requests, or in one step with the prefill
        of another request."""
        context = self._context(attention.config)
        self._add_request(context, 0, self.prompt_len)
        for request_id in range(1, num_cobatched + 1):
            self._add_request(context, request_id, 8 + request_id)
        self._step(attention, context, {0: inputs["prompt"]})
        num_active = context.total_request_count - context.paused_request_count
        context.update_requests(
            active_requests_mask=torch.ones(num_active, dtype=torch.int32),
            new_tokens=torch.zeros(num_active, dtype=torch.int64),
        )
        if cobatched_prefill:
            self._add_request(context, num_cobatched + 1, 40)
        outputs, decode_only = self._step(attention, context, {0: inputs["token"]})
        assert decode_only is not cobatched_prefill
        return outputs[0]

    def _prefill(self, attention, inputs):
        """Request 0's output for its decode token when that token ends its prompt instead."""
        context = self._context(attention.config)
        self._add_request(context, 0, self.prompt_len + 1)
        prompt = torch.cat((inputs["prompt"], inputs["token"]))
        outputs, decode_only = self._step(attention, context, {0: prompt})
        assert not decode_only
        return outputs[0][-1:]

    def test_batch_invariant_decode_is_independent_of_cobatch(self):
        """In batch-invariant mode a request's decode output is bitwise the same alone, next to
        31 other decoding requests, and in a step that also prefills another request."""
        attention = self._attention(batch_invariant_mode=True, attention_backend=AttnBackend.flash)
        inputs = self._inputs(attention.config.hidden_size)
        with set_batch_invariant_mode(True):
            alone = self._decode(attention, inputs)
            cobatched = self._decode(attention, inputs, num_cobatched=31)
            beside_prefill = self._decode(attention, inputs, cobatched_prefill=True)
        assert torch.isfinite(alone).all()
        assert torch.equal(alone, cobatched)
        assert torch.equal(alone, beside_prefill)

    def test_batch_invariant_decode_matches_unabsorbed_prefill(self):
        """In batch-invariant mode a decode step runs the unabsorbed attention of a prefill: its
        output is bitwise the prefill's output for the same token."""
        attention = self._attention(batch_invariant_mode=True, attention_backend=AttnBackend.flash)
        inputs = self._inputs(attention.config.hidden_size)
        with set_batch_invariant_mode(True):
            decoded = self._decode(attention, inputs)
            prefilled = self._prefill(attention, inputs)
        assert torch.equal(decoded, prefilled)

    @pytest.mark.launch_on_gb200
    def test_decode_step_runs_on_this_device(self):
        """A decode-only step, co-batched with three other requests, matches the prefill of the
        same token on any device: with FlashMLA on SM90, and unabsorbed elsewhere. On Blackwell
        FlashMLA's dense decode raises, so the layer must not pick it there."""
        on_sm90 = torch.cuda.get_device_capability() == (9, 0) and attention_module.HAVE_FMLA
        if on_sm90 and not _flash_mla_decode_runs():
            pytest.skip("flash_mla was built without its SM90 decode kernels")
        attention = self._attention()
        inputs = self._inputs(attention.config.hidden_size)

        decoded = self._decode(attention, inputs, num_cobatched=3)
        prefilled = self._prefill(attention, inputs)

        assert attention.absorbed_decode_kernel == ("flash_mla" if on_sm90 else None)
        error = ((decoded.float() - prefilled.float()).norm() / prefilled.float().norm()).item()
        assert error < 0.05, f"relative error {error:.3g}"


@pytest.mark.parametrize(
    ("capability", "have_flash_mla", "latent_shape", "expected"),
    [
        pytest.param((9, 0), True, (512, 64), "flash_mla", id="sm90"),
        pytest.param((9, 0), False, (512, 64), None, id="sm90-no-fmla"),
        pytest.param((9, 0), True, (256, 64), None, id="sm90-rank256"),
        pytest.param((10, 0), True, (512, 64), None, id="sm100"),
        pytest.param((10, 3), True, (512, 64), None, id="sm103"),
        pytest.param((12, 0), True, (512, 64), None, id="sm120"),
        pytest.param((8, 0), True, (512, 64), None, id="sm80"),
    ],
)
def test_absorbed_mla_decode_kernel_follows_device(
    capability, have_flash_mla, latent_shape, expected
):
    """FlashMLA runs absorbed MLA decode only on SM90, for DeepSeek's latent shape; a layer it
    does not cover, on Blackwell for example, gets no absorbed decode kernel, and a reason."""
    config = SimpleNamespace(kv_lora_rank=latent_shape[0], qk_pos_emb_head_dim=latent_shape[1])
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "get_device_capability", return_value=capability),
        mock.patch.object(attention_module, "HAVE_FMLA", have_flash_mla),
    ):
        kernel, reason = attention_module.resolve_absorbed_mla_decode_kernel(config)
    assert kernel == expected
    assert bool(reason) is (expected is None)


def _fused_kv_rope_quant_config(**overrides):
    kwargs = dict(
        num_layers=1,
        hidden_size=512,
        num_attention_heads=16,
        attention_dropout=0.0,
        use_cpu_initialization=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        qk_layernorm=True,
        fp8="e4m3",
        fp8_recipe="mxfp8",
        fp8_dot_product_attention=True,
        q_lora_rank=512,
        kv_lora_rank=512,
        qk_head_dim=128,
        v_head_dim=128,
        qk_pos_emb_head_dim=64,
        rope_type="yarn",
        rotary_base=10000,
        original_max_position_embeddings=256,
        apply_rope_fusion=True,
        use_fused_mla_kv_rope_quant=True,
    )
    kwargs.update(overrides)
    return MLATransformerConfig(**kwargs)


# The TE kernels of the fused query path and of the fused up-projection gradients.
_FUSED_Q_ROPE_TE_KERNELS = ("fused_mla_q_rope_mxfp8",)
_FUSED_UP_PROJ_GRAD_TE_KERNELS = (
    "fused_mla_q_rope_backward_mxfp8",
    "fused_mla_kv_split_backward_mxfp8",
)


@contextlib.contextmanager
def _without_te_kernels(names):
    """As with a Transformer Engine that lacks the kernels ``names``."""
    with contextlib.ExitStack() as stack:
        for name in names:
            stack.enter_context(mock.patch.object(mla_module, name, None))
        yield


class TestFusedMLARoPEQuantSelection:
    """use_fused_mla_kv_rope_quant selects the fastest fused path that Transformer Engine
    provides, and otherwise keeps a slower fused path without a warning."""

    @pytest.fixture(scope='function', autouse=True)
    def setup_and_teardown(self):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        yield
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("te_kernels", ["kv", "kv_q", "kv_q_up_proj_grad"])
    @pytest.mark.parametrize("kv_rope_quant", [False, True])
    def test_selection(self, monkeypatch, kv_rope_quant, te_kernels):
        if mla_module._FusedMLARoPEKVSplit is None:
            pytest.skip("The Triton MLA RoPE kernels are unavailable")
        # Only the presence of the TE kernels matters here: none of them is called.
        present = ["fused_mla_kv_rope_mxfp8", "mxfp8_quantize_only", "mxfp8_transpose_swizzle"]
        missing = []
        for group, names in (
            ("_q", _FUSED_Q_ROPE_TE_KERNELS),
            ("_up_proj_grad", _FUSED_UP_PROJ_GRAD_TE_KERNELS),
        ):
            (present if group in te_kernels else missing).extend(names)
        for name in present:
            if getattr(mla_module, name) is None:
                monkeypatch.setattr(mla_module, name, mock.Mock())
        for name in missing:
            monkeypatch.setattr(mla_module, name, None)
        config = _fused_kv_rope_quant_config(use_fused_mla_kv_rope_quant=kv_rope_quant)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            module = MLASelfAttention(
                config,
                get_mla_self_attn_submodules(),
                layer_number=1,
                attn_mask_type=AttnMaskType.causal,
            )
        assert module._use_fused_kv_rope_quant == kv_rope_quant
        assert module._use_fused_qkv_rope_quant == (kv_rope_quant and "_q" in te_kernels)
        assert module._use_fused_up_proj_grad_quant == (
            kv_rope_quant and "_up_proj_grad" in te_kernels
        )
        assert not [w for w in caught if "rope" in str(w.message).lower()]


def test_fused_qkv_rope_quant_kv_size_limit(monkeypatch, caplog):
    """TE's query RoPE + MXFP8 kernel rejects a BF16 key/value up-projection output of 2 GiB or
    more; such shapes are not selected for it, and this is logged once."""
    monkeypatch.setattr(mla_module, "_logged_fused_mla_qkv_rope_quant_size", False)
    # 8192 tokens, batch size 4, 128 heads: exactly 2 GiB.
    at_limit = torch.empty(8192, 4, 128, 256, dtype=torch.bfloat16, device="meta")
    below_limit = torch.empty(8191, 4, 128, 256, dtype=torch.bfloat16, device="meta")
    with caplog.at_level(logging.INFO, logger=mla_module.__name__):
        assert mla_module._fits_fused_mla_qkv_rope_quant_kernels(below_limit)
        assert not caplog.records
        assert not mla_module._fits_fused_mla_qkv_rope_quant_kernels(at_limit)
        assert not mla_module._fits_fused_mla_qkv_rope_quant_kernels(at_limit)
        assert mla_module._fits_fused_mla_qkv_rope_quant_kernels(below_limit)
    assert [r.levelno for r in caplog.records] == [logging.INFO]
    assert "2 GiB limit" in caplog.records[0].getMessage()


def test_up_proj_grad_quant_not_used_in_te_debug_iterations():
    """When TE's debug tools are enabled for a projection in this iteration (e.g.
    DisableQuantizationGEMM requesting a high-precision backward), the projection keeps its BF16
    grad_output."""
    recipe = pytest.importorskip("transformer_engine.common.recipe")
    projection = SimpleNamespace(fp8=True, fp8_meta={"recipe": recipe.MXFP8BlockScaling()})
    assert mla_module._quantizes_grad_output_to_mxfp8_e4m3(projection)
    projection.debug_enabled_in_this_iteration = True
    assert not mla_module._quantizes_grad_output_to_mxfp8_e4m3(projection)
    projection.debug_enabled_in_this_iteration = False
    assert mla_module._quantizes_grad_output_to_mxfp8_e4m3(projection)


@pytest.mark.parametrize("dpa_option", ["fp8_dot_product_attention", "attention_dropout"])
def test_fused_kv_rope_quant_config_requires_mxfp8_attention(dpa_option):
    overrides = (
        {"fp8_dot_product_attention": False}
        if dpa_option == "fp8_dot_product_attention"
        else {"attention_dropout": 0.1}
    )
    with pytest.raises(ValueError, match="use_fused_mla_kv_rope_quant"):
        _fused_kv_rope_quant_config(**overrides)


def test_fused_kv_rope_quant_config_accepts_fp4():
    """FP4 models may run MXFP8 attention; whether they do is decided at run time."""
    config = _fused_kv_rope_quant_config(fp8=None, fp4="e2m1")
    assert config.use_fused_mla_kv_rope_quant and config.fp4


def _gate_with_recipe(recipe, dpa_recipe="", dpa_format="HYBRID", dpa_bwd="1"):
    """Evaluate _is_mxfp8_attention_active under recipe. NVTE_DPA_FP8_RECIPE and
    NVTE_DPA_FP8_FORMAT are read at import (as Transformer Engine does), so patch the module
    constants rather than the environment."""
    manager = mock.Mock()
    manager.is_fp8_enabled.return_value = True
    manager.get_fp8_recipe.return_value = recipe
    with (
        mock.patch.object(mla_module, "FP8GlobalStateManager", manager),
        mock.patch.object(mla_module, "_DPA_FP8_RECIPE", dpa_recipe),
        mock.patch.object(mla_module, "_DPA_FP8_FORMAT", dpa_format),
        mock.patch.dict(os.environ, {"NVTE_FP8_DPA_BWD": dpa_bwd}),
    ):
        return mla_module._is_mxfp8_attention_active()


@pytest.mark.parametrize(
    "recipe_name, dpa_recipe, dpa_format, expected",
    [
        ("MXFP8BlockScaling", "", "HYBRID", True),
        ("MXFP8BlockScaling", "MXFP8BlockScaling", "E5M2", True),
        ("MXFP8BlockScaling", "Float8CurrentScaling", "HYBRID", False),
        ("MXFP8BlockScaling", "DelayedScaling", "HYBRID", False),
        ("MXFP8BlockScaling", "F16", "HYBRID", False),
        ("NVFP4BlockScaling", "MXFP8BlockScaling", "HYBRID", True),
        ("NVFP4BlockScaling", "MXFP8BlockScaling", "E4M3", True),
        ("NVFP4BlockScaling", "MXFP8BlockScaling", "E5M2", False),
        ("NVFP4BlockScaling", "", "E4M3", False),
        ("NVFP4BlockScaling", "DelayedScaling", "E4M3", False),
        ("NVFP4BlockScaling", "Float8CurrentScaling", "E4M3", False),
        ("Float8CurrentScaling", "MXFP8BlockScaling", "E4M3", False),
    ],
)
def test_is_mxfp8_attention_active(recipe_name, dpa_recipe, dpa_format, expected):
    """Attention runs in MXFP8 for MXFP8 recipes unless NVTE_DPA_FP8_RECIPE switches it away, and
    for NVFP4 recipes only with NVTE_DPA_FP8_RECIPE=MXFP8BlockScaling in an E4M3-forward format."""
    te_recipe = pytest.importorskip("transformer_engine.common.recipe")
    recipe = getattr(te_recipe, recipe_name)(fp8_dpa=True)
    assert _gate_with_recipe(recipe, dpa_recipe, dpa_format) is expected


@pytest.mark.parametrize("recipe_name", ["MXFP8BlockScaling", "NVFP4BlockScaling"])
def test_is_mxfp8_attention_active_requires_fp8_dpa_and_fp8_backward(recipe_name):
    """Without FP8 DPA or with NVTE_FP8_DPA_BWD=0 attention does not take MXFP8 inputs."""
    te_recipe = pytest.importorskip("transformer_engine.common.recipe")
    with_dpa = getattr(te_recipe, recipe_name)(fp8_dpa=True)
    assert _gate_with_recipe(with_dpa, "MXFP8BlockScaling", "E4M3") is True
    assert _gate_with_recipe(with_dpa, "MXFP8BlockScaling", "E4M3", dpa_bwd="0") is False
    without_dpa = getattr(te_recipe, recipe_name)(fp8_dpa=False)
    assert _gate_with_recipe(without_dpa, "MXFP8BlockScaling", "E4M3") is False


def test_is_mxfp8_attention_active_custom_recipe():
    """Custom recipes take their attention quantizers from their factory, so an
    NVTE_DPA_FP8_RECIPE left over from an NVFP4 run must not enable the fused path."""
    te_recipe = pytest.importorskip("transformer_engine.common.recipe")
    if not hasattr(te_recipe, "CustomRecipe"):
        pytest.skip("Transformer Engine lacks CustomRecipe")
    recipe = te_recipe.CustomRecipe(qfactory=lambda *args, **kwargs: None, fp8_dpa=True)
    assert recipe.custom()
    assert _gate_with_recipe(recipe, "MXFP8BlockScaling", "E4M3") is False
    assert _gate_with_recipe(recipe, "MXFP8BlockScaling", "HYBRID") is False


def test_is_mxfp8_attention_active_ignores_runtime_dpa_env():
    """Transformer Engine reads NVTE_DPA_FP8_RECIPE/FORMAT once, at import, so setting them
    later does not change its attention recipe, and must not change the gate either."""
    te_recipe = pytest.importorskip("transformer_engine.common.recipe")
    recipe = te_recipe.NVFP4BlockScaling(fp8_dpa=True)
    env = {"NVTE_DPA_FP8_RECIPE": "MXFP8BlockScaling", "NVTE_DPA_FP8_FORMAT": "E4M3"}
    with mock.patch.dict(os.environ, env):
        assert _gate_with_recipe(recipe, dpa_recipe="", dpa_format="HYBRID") is False


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(
    get_device_arch_version() < 10,
    reason="The fused MLA key/value RoPE + MXFP8 kernel requires Blackwell architecture",
)
class TestFusedMLAKVRoPEQuant:
    """use_fused_mla_kv_rope_quant feeds attention the same MXFP8 q/k/v as the unfused path."""

    @pytest.fixture(scope='function', autouse=True)
    def setup_and_teardown(self):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        yield
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("variant", ["mla", "fused_mla", "fused_q_uproj", "fp4"])
    def test_matches_unfused_path(self, variant):
        if mla_module.fused_mla_kv_rope_mxfp8 is None:
            pytest.skip("Transformer Engine lacks fused_mla_kv_rope_mxfp8")
        overrides, hidden_size, batch_size = {}, 512, 2
        if variant == "fused_q_uproj":
            fused_q_up_proj = mla_module.FusedMLAQUpProjRopeQuant
            if fused_q_up_proj is None or not fused_q_up_proj.is_supported():
                pytest.skip("Fused MLA Q up-projection requires SM100+ and cuDNN frontend 1.27+")
            # Both modules take the fused Q up-projection (with its DeepSeek-V3 head count and
            # q_lora_rank), whose query is already quantized; only the key/value path differs.
            overrides = dict(
                use_fused_mla_q_uproj=True,
                hidden_size=256,
                num_attention_heads=128,
                q_lora_rank=1536,
                kv_lora_rank=32,
            )
            hidden_size, batch_size = 256, 1
        env = {
            "NVTE_FUSED_ATTN": "1",
            "NVTE_FLASH_ATTN": "0",
            "NVTE_ALLOW_NONDETERMINISTIC_ALGO": "0",
        }
        quantization_context, dpa_recipe = get_fp8_context, contextlib.nullcontext()
        mla_dpa_recipe = contextlib.nullcontext()
        if variant == "fp4":
            # NVFP4 linears with MXFP8 attention. TE and the gate read NVTE_DPA_FP8_RECIPE and
            # NVTE_DPA_FP8_FORMAT at import, so patch their module-level copies too.
            from transformer_engine.common.recipe import Format
            from transformer_engine.pytorch.attention.dot_product_attention import (
                dot_product_attention as te_dpa,
            )

            overrides = dict(fp8=None, fp4="e2m1")
            env.update(NVTE_DPA_FP8_RECIPE="MXFP8BlockScaling", NVTE_DPA_FP8_FORMAT="E4M3")
            quantization_context = get_fp4_context
            dpa_recipe = mock.patch.multiple(
                te_dpa, _dpa_fp8_recipe="MXFP8BlockScaling", _dpa_fp8_format=Format.E4M3
            )
            mla_dpa_recipe = mock.patch.multiple(
                mla_module, _DPA_FP8_RECIPE="MXFP8BlockScaling", _DPA_FP8_FORMAT="E4M3"
            )
        with mock.patch.dict(os.environ, env, clear=False), dpa_recipe, mla_dpa_recipe:
            attention_cls, submodules = (
                (FusedMLASelfAttention, get_fused_mla_submodules())
                if variant == "fused_mla"
                else (MLASelfAttention, get_mla_self_attn_submodules())
            )
            modules = []
            for fused in (False, True):
                config = _fused_kv_rope_quant_config(use_fused_mla_kv_rope_quant=fused, **overrides)
                modules.append(
                    attention_cls(
                        config, submodules, layer_number=1, attn_mask_type=AttnMaskType.causal
                    )
                    .cuda()
                    .bfloat16()
                )
            reference, fused = modules
            fused.load_state_dict(reference.state_dict())
            assert fused._use_fused_kv_rope_quant and not reference._use_fused_kv_rope_quant
            if variant == "fused_q_uproj":
                assert fused._use_fused_q_uproj and reference._use_fused_q_uproj

            torch.manual_seed(0)
            hidden_states = torch.randn(
                256, batch_size, hidden_size, dtype=torch.bfloat16, device="cuda"
            )
            grad_output = torch.randn_like(hidden_states)
            spy = mock.patch.object(
                mla_module, "fused_mla_kv_rope_mxfp8", wraps=mla_module.fused_mla_kv_rope_mxfp8
            )
            results = []
            for attention in (reference, fused):
                x = hidden_states.clone().requires_grad_(True)
                # NVFP4 stochastic rounding draws from the RNG: give both passes the same draws.
                torch.manual_seed(1)
                with spy as kernel, quantization_context(config):
                    output, _ = attention(x, None)
                output.backward(grad_output)
                calls = kernel.call_count
                grads = {
                    name: p.grad for name, p in attention.named_parameters() if p.grad is not None
                }
                results.append((output.detach(), x.grad, grads, calls))
            (ref_out, ref_dx, ref_grads, ref_calls), (out, dx, grads, calls) = results

        assert ref_calls == 0 and calls == 1
        assert torch.equal(out, ref_out)
        assert torch.equal(dx, ref_dx)
        assert grads.keys() == ref_grads.keys()
        assert "linear_kv_up_proj.weight" in grads
        for name, grad in grads.items():
            assert torch.equal(grad, ref_grads[name]), name

    @pytest.mark.parametrize("case", ["fp16", "fp8_dpa_bwd_off"])
    def test_falls_back_to_unfused_path(self, case):
        """FP16 inputs (the kernel takes BF16) and NVTE_FP8_DPA_BWD=0 (attention keeps the BF16
        q/k/v for its backward) take the unfused path: the kernel is not called and outputs and
        gradients match the option off."""
        if mla_module.fused_mla_kv_rope_mxfp8 is None:
            pytest.skip("Transformer Engine lacks fused_mla_kv_rope_mxfp8")
        dtype, overrides = torch.bfloat16, {}
        env = {
            "NVTE_FUSED_ATTN": "1",
            "NVTE_FLASH_ATTN": "0",
            "NVTE_ALLOW_NONDETERMINISTIC_ALGO": "0",
        }
        if case == "fp16":
            dtype = torch.float16
            overrides = dict(bf16=False, fp16=True, params_dtype=torch.float16)
        else:
            env["NVTE_FP8_DPA_BWD"] = "0"
        with mock.patch.dict(os.environ, env, clear=False):
            modules = []
            for fused in (False, True):
                config = _fused_kv_rope_quant_config(use_fused_mla_kv_rope_quant=fused, **overrides)
                modules.append(
                    MLASelfAttention(
                        config,
                        get_mla_self_attn_submodules(),
                        layer_number=1,
                        attn_mask_type=AttnMaskType.causal,
                    )
                    .cuda()
                    .to(dtype)
                )
            reference, fused = modules
            fused.load_state_dict(reference.state_dict())
            assert fused._use_fused_kv_rope_quant

            torch.manual_seed(0)
            hidden_states = torch.randn(256, 2, 512, dtype=dtype, device="cuda")
            grad_output = torch.randn_like(hidden_states)
            results = []
            for attention in (reference, fused):
                x = hidden_states.clone().requires_grad_(True)
                with (
                    mock.patch.object(
                        mla_module,
                        "fused_mla_kv_rope_mxfp8",
                        wraps=mla_module.fused_mla_kv_rope_mxfp8,
                    ) as kernel,
                    get_fp8_context(config),
                ):
                    output, _ = attention(x, None)
                output.backward(grad_output)
                grads = {
                    name: p.grad for name, p in attention.named_parameters() if p.grad is not None
                }
                results.append((output.detach(), x.grad, grads, kernel.call_count))
            (ref_out, ref_dx, ref_grads, ref_calls), (out, dx, grads, calls) = results

        assert ref_calls == 0 and calls == 0
        assert torch.equal(out, ref_out)
        assert torch.equal(dx, ref_dx)
        assert grads.keys() == ref_grads.keys()
        for name, grad in grads.items():
            assert torch.equal(grad, ref_grads[name]), name

    def test_eval_uses_unfused_path(self):
        if mla_module.fused_mla_kv_rope_mxfp8 is None:
            pytest.skip("Transformer Engine lacks fused_mla_kv_rope_mxfp8")
        config = _fused_kv_rope_quant_config()
        attention = (
            MLASelfAttention(
                config,
                get_mla_self_attn_submodules(),
                layer_number=1,
                attn_mask_type=AttnMaskType.causal,
            )
            .cuda()
            .bfloat16()
            .eval()
        )
        hidden_states = torch.randn(256, 2, 512, dtype=torch.bfloat16, device="cuda")
        with (
            mock.patch.object(
                mla_module, "fused_mla_kv_rope_mxfp8", wraps=mla_module.fused_mla_kv_rope_mxfp8
            ) as kernel,
            torch.no_grad(),
            get_fp8_context(config),
        ):
            attention(hidden_states, None)
        assert kernel.call_count == 0


def _run_mla_fwd_bwd(attention, config, hidden_states, grad_output, spies=()):
    """Forward and backward of an MLA module; returns (output, dx, parameter grads, spy calls)."""
    x = hidden_states.clone().requires_grad_(True)
    with contextlib.ExitStack() as stack:
        mocks = [
            stack.enter_context(
                mock.patch.object(mla_module, name, wraps=getattr(mla_module, name))
            )
            for name in spies
        ]
        stack.enter_context(get_fp8_context(config))
        output, _ = attention(x, None)
        output.backward(grad_output)
        calls = [m.call_count for m in mocks]
    grads = {name: p.grad for name, p in attention.named_parameters() if p.grad is not None}
    return output.detach(), x.grad, grads, calls


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="The fused MLA RoPE + MXFP8 kernels require SM100+",
)
class TestFusedMLAQKVRoPEQuant:
    """The fused query kernel path of use_fused_mla_kv_rope_quant feeds attention the same MXFP8
    q/k/v, and gives the same gradients, as the key/value-only path (Transformer Engine without
    the query kernel) and as the unfused path."""

    @pytest.fixture(scope='function', autouse=True)
    def setup_and_teardown(self):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        yield
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("variant", ["mla", "fused_mla"])
    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_matches_kv_rope_quant_and_unfused_paths(self, variant, batch_size):
        if mla_module.fused_mla_q_rope_mxfp8 is None:
            pytest.skip("Transformer Engine lacks fused_mla_q_rope_mxfp8")
        env = {
            "NVTE_FUSED_ATTN": "1",
            "NVTE_FLASH_ATTN": "0",
            "NVTE_ALLOW_NONDETERMINISTIC_ALGO": "0",
        }
        spies = ("fused_mla_q_rope_mxfp8", "fused_mla_kv_rope_mxfp8", "mxfp8_transpose_swizzle")
        with mock.patch.dict(os.environ, env, clear=False):
            attention_cls, submodules = (
                (FusedMLASelfAttention, get_fused_mla_submodules())
                if variant == "fused_mla"
                else (MLASelfAttention, get_mla_self_attn_submodules())
            )
            # (use_fused_mla_kv_rope_quant, TE kernels made unavailable): unfused, key/value-only
            # and fused query paths. The fused up-projection gradients are tested below.
            options = [
                (False, ()),
                (True, _FUSED_Q_ROPE_TE_KERNELS + _FUSED_UP_PROJ_GRAD_TE_KERNELS),
                (True, _FUSED_UP_PROJ_GRAD_TE_KERNELS),
            ]
            modules, configs = [], []
            for kv_rope, missing_te_kernels in options:
                config = _fused_kv_rope_quant_config(use_fused_mla_kv_rope_quant=kv_rope)
                configs.append(config)
                with _without_te_kernels(missing_te_kernels):
                    module = attention_cls(
                        config, submodules, layer_number=1, attn_mask_type=AttnMaskType.causal
                    )
                modules.append(module.cuda().bfloat16())
            for module in modules[1:]:
                module.load_state_dict(modules[0].state_dict())
            assert [m._use_fused_qkv_rope_quant for m in modules] == [False, False, True]

            torch.manual_seed(0)
            hidden_states = torch.randn(256, batch_size, 512, dtype=torch.bfloat16, device="cuda")
            grad_output = torch.randn_like(hidden_states)
            results = [
                _run_mla_fwd_bwd(m, c, hidden_states, grad_output, spies)
                for m, c in zip(modules, configs)
            ]

        # (q kernel, kv kernel, scale permute + swizzle) calls per path.
        assert [r[3] for r in results] == [[0, 0, 0], [0, 1, 1], [1, 1, 0]]
        out, dx, grads, _ = results[2]
        for ref_out, ref_dx, ref_grads, _ in results[:2]:
            assert torch.equal(out, ref_out)
            assert torch.equal(dx, ref_dx)
            assert grads.keys() == ref_grads.keys()
            assert "linear_q_up_proj.weight" in grads and "linear_kv_up_proj.weight" in grads
            for name, grad in grads.items():
                assert torch.equal(grad, ref_grads[name]), name

    def test_fp32_rope_tables_use_kv_rope_quant_path(self):
        """The kernels take BF16 cos / sin; other tables keep the key/value-only path."""
        if mla_module.fused_mla_q_rope_mxfp8 is None:
            pytest.skip("Transformer Engine lacks fused_mla_q_rope_mxfp8")
        config = _fused_kv_rope_quant_config()
        attention = (
            MLASelfAttention(
                config,
                get_mla_self_attn_submodules(),
                layer_number=1,
                attn_mask_type=AttnMaskType.causal,
            )
            .cuda()
            .bfloat16()
        )
        rotary = attention.rotary_pos_emb
        original = rotary.get_cached_cos_sin

        def fp32_tables(*args, **kwargs):
            return tuple(t.float() for t in original(*args, **kwargs))

        hidden_states = torch.randn(256, 2, 512, dtype=torch.bfloat16, device="cuda")
        with (
            mock.patch.dict(
                os.environ, {"NVTE_FUSED_ATTN": "1", "NVTE_FLASH_ATTN": "0"}, clear=False
            ),
            mock.patch.object(rotary, "get_cached_cos_sin", side_effect=fp32_tables),
        ):
            _, _, _, calls = _run_mla_fwd_bwd(
                attention,
                config,
                hidden_states,
                torch.randn_like(hidden_states),
                ("fused_mla_q_rope_mxfp8", "fused_mla_kv_rope_mxfp8"),
            )
        assert calls == [0, 1]

    @pytest.mark.parametrize("over_limit", [False, True])
    def test_kv_size_limit_uses_kv_rope_quant_path(self, monkeypatch, caplog, over_limit):
        """At or above the query kernel's key/value size limit (lowered here to the test shape)
        the module keeps the key/value-only path, and logs it once."""
        if mla_module.fused_mla_q_rope_mxfp8 is None:
            pytest.skip("Transformer Engine lacks fused_mla_q_rope_mxfp8")
        config = _fused_kv_rope_quant_config()
        attention = (
            MLASelfAttention(
                config,
                get_mla_self_attn_submodules(),
                layer_number=1,
                attn_mask_type=AttnMaskType.causal,
            )
            .cuda()
            .bfloat16()
        )
        s, b = 256, 2
        kv_bytes = s * b * attention.num_attention_heads_per_partition * 256 * 2
        limit = kv_bytes if over_limit else kv_bytes + 1
        monkeypatch.setattr(mla_module, "_FUSED_MLA_QKV_ROPE_QUANT_MAX_KV_BYTES", limit)
        monkeypatch.setattr(mla_module, "_logged_fused_mla_qkv_rope_quant_size", False)
        hidden_states = torch.randn(s, b, 512, dtype=torch.bfloat16, device="cuda")
        with (
            mock.patch.dict(
                os.environ, {"NVTE_FUSED_ATTN": "1", "NVTE_FLASH_ATTN": "0"}, clear=False
            ),
            caplog.at_level(logging.INFO, logger=mla_module.__name__),
        ):
            _, _, _, calls = _run_mla_fwd_bwd(
                attention,
                config,
                hidden_states,
                torch.randn_like(hidden_states),
                ("fused_mla_q_rope_mxfp8", "fused_mla_kv_rope_mxfp8", "mxfp8_transpose_swizzle"),
            )
        logged = [r for r in caplog.records if "2 GiB limit" in r.getMessage()]
        assert len(logged) == (1 if over_limit else 0)
        assert calls == ([0, 1, 1] if over_limit else [1, 1, 0])

    def test_cuda_graph_replay(self):
        """The query and key/value autograd functions, forward and backward, captured in a CUDA
        graph and replayed on new inputs give the eager results."""
        if mla_module.fused_mla_q_rope_mxfp8 is None:
            pytest.skip("Transformer Engine lacks fused_mla_q_rope_mxfp8")
        s, b, h = 256, 2, 8
        static = dict(
            q=torch.empty(s, b, h, 192, device="cuda", dtype=torch.bfloat16),
            kv=torch.empty(s, b, h, 256, device="cuda", dtype=torch.bfloat16),
            kv_down=torch.empty(s, b, 576, device="cuda", dtype=torch.bfloat16),
            dq=torch.empty(s, b, h, 192, device="cuda", dtype=torch.bfloat16),
            dk=torch.empty(s, b, h, 192, device="cuda", dtype=torch.bfloat16),
            dv=torch.empty(s, b, h, 128, device="cuda", dtype=torch.bfloat16),
            cos=torch.empty(s, 1, 1, 64, device="cuda", dtype=torch.bfloat16),
            sin=torch.empty(s, 1, 1, 64, device="cuda", dtype=torch.bfloat16),
        )

        def fill(seed):
            torch.manual_seed(seed)
            for t in static.values():
                t.copy_(torch.randn_like(t))

        def step():
            q = static["q"].detach().requires_grad_(True)
            kv = static["kv"].detach().requires_grad_(True)
            kv_down = static["kv_down"].detach().requires_grad_(True)
            k_pos_emb = kv_down[..., 512:].unsqueeze(-2)
            cos, sin = static["cos"], static["sin"]
            query = mla_module._FusedQRoPEQuantForFusedAttn.apply(q, cos, sin)
            key, value = mla_module._FusedKVRoPEQuantForFusedAttn.apply(
                kv, k_pos_emb, cos, sin, 64, 128, 128, True
            )
            dq, dkv, dkv_down = torch.autograd.grad(
                [query, key, value],
                [q, kv, kv_down],
                [static["dq"].clone(), static["dk"], static["dv"]],
            )
            buffers = [
                getattr(t, name)
                for t in (query, key, value)
                for name in (
                    "_rowwise_data",
                    "_rowwise_scale_inv",
                    "_columnwise_data",
                    "_columnwise_scale_inv",
                )
            ]
            return buffers + [dq, dkv, dkv_down]

        fill(0)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                step()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graphed = step()
        for seed in (1, 2):
            fill(seed)
            graph.replay()
            eager = step()
            for i, (a, e) in enumerate(zip(graphed, eager)):
                assert torch.equal(a.view(torch.uint8), e.view(torch.uint8)), i


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="The fused MLA RoPE + MXFP8 kernels require SM100+",
)
class TestFusedMLAUpProjGradQuant:
    """The fused up-projection gradient path of use_fused_mla_kv_rope_quant gives the
    up-projections the MXFP8 grad_output they would have quantized: same outputs and gradients as
    the fused query path (Transformer Engine without the MXFP8 RoPE backward kernels) and the
    unfused path."""

    @pytest.fixture(scope='function', autouse=True)
    def setup_and_teardown(self):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        yield
        Utils.destroy_model_parallel()

    SPIES = (
        "fused_mla_q_rope_backward_mxfp8",
        "fused_mla_kv_split_backward_mxfp8",
        "fused_mla_q_rope_mxfp8",
    )

    def _compare(self, variant, batch_size, fp8="e4m3", setup_fused=None):
        if mla_module.fused_mla_q_rope_backward_mxfp8 is None:
            pytest.skip("Transformer Engine lacks fused_mla_q_rope_backward_mxfp8")
        env = {
            "NVTE_FUSED_ATTN": "1",
            "NVTE_FLASH_ATTN": "0",
            "NVTE_ALLOW_NONDETERMINISTIC_ALGO": "0",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            attention_cls, submodules = (
                (FusedMLASelfAttention, get_fused_mla_submodules())
                if variant == "fused_mla"
                else (MLASelfAttention, get_mla_self_attn_submodules())
            )
            # (use_fused_mla_kv_rope_quant, TE kernels made unavailable): unfused, fused query
            # and fused up-projection gradient paths.
            options = [(False, ()), (True, _FUSED_UP_PROJ_GRAD_TE_KERNELS), (True, ())]
            modules, configs = [], []
            for kv_rope, missing_te_kernels in options:
                config = _fused_kv_rope_quant_config(fp8=fp8, use_fused_mla_kv_rope_quant=kv_rope)
                configs.append(config)
                with _without_te_kernels(missing_te_kernels):
                    module = attention_cls(
                        config, submodules, layer_number=1, attn_mask_type=AttnMaskType.causal
                    )
                modules.append(module.cuda().bfloat16())
            for module in modules[1:]:
                module.load_state_dict(modules[0].state_dict())
            assert [m._use_fused_up_proj_grad_quant for m in modules] == [False, False, True]
            if setup_fused is not None:
                setup_fused(modules[2])

            torch.manual_seed(0)
            hidden_states = torch.randn(256, batch_size, 512, dtype=torch.bfloat16, device="cuda")
            grad_output = torch.randn_like(hidden_states)
            results = [
                _run_mla_fwd_bwd(m, c, hidden_states, grad_output, self.SPIES)
                for m, c in zip(modules, configs)
            ]
        out, dx, grads, _ = results[2]
        for ref_out, ref_dx, ref_grads, _ in results[:2]:
            assert torch.equal(out, ref_out)
            assert torch.equal(dx, ref_dx)
            assert grads.keys() == ref_grads.keys()
            for name in ("linear_q_up_proj.weight", "linear_kv_up_proj.weight"):
                assert name in grads
            for name, grad in grads.items():
                assert torch.equal(grad, ref_grads[name]), name
        return [r[3] for r in results]

    @pytest.mark.parametrize("variant", ["mla", "fused_mla"])
    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_matches_qkv_rope_quant_and_unfused_paths(self, variant, batch_size):
        calls = self._compare(variant, batch_size)
        # (q backward + MXFP8, kv split backward + MXFP8, q RoPE + MXFP8) calls per path.
        assert calls == [[0, 0, 0], [0, 0, 1], [1, 1, 1]]

    def test_hybrid_recipe_uses_qkv_rope_quant_path(self):
        """With E5M2 gradients (fp8='hybrid') the projections do not quantize grad_output to
        E4M3, so the fused backward kernels do not run; results still match."""
        calls = self._compare("mla", 2, fp8="hybrid")
        assert calls == [[0, 0, 0], [0, 0, 1], [0, 0, 1]]

    @pytest.mark.parametrize("projection", ["linear_q_up_proj", "linear_kv_up_proj"])
    def test_te_debug_iteration_keeps_bf16_grad_output(self, projection):
        """In an iteration where TE's debug tools are enabled for an up-projection (they may ask
        for a high-precision backward, e.g. DisableQuantizationGEMM), the RoPE backward gives it
        the BF16 gradient; results still match."""

        def enable_debug(module):
            # What TE's is_debug_iter() records on the module for this iteration.
            getattr(module, projection).debug_enabled_in_this_iteration = True

        calls = self._compare("mla", 2, setup_fused=enable_debug)
        assert calls == [[0, 0, 0], [0, 0, 1], [0, 0, 1]]

    def test_cuda_graph_replay(self):
        """The two autograd functions, forward and backward, captured in a CUDA graph and
        replayed on new inputs give the eager results (MXFP8 gradients included)."""
        if mla_module.fused_mla_q_rope_backward_mxfp8 is None:
            pytest.skip("Transformer Engine lacks fused_mla_q_rope_backward_mxfp8")
        s, b, h = 256, 2, 8
        static = dict(
            q=torch.empty(s, b, h * 192, device="cuda", dtype=torch.bfloat16),
            kv=torch.empty(s, b, h * 256, device="cuda", dtype=torch.bfloat16),
            kv_down=torch.empty(s, b, 576, device="cuda", dtype=torch.bfloat16),
            dq=torch.empty(s, b, h, 192, device="cuda", dtype=torch.bfloat16),
            dk=torch.empty(s, b, h, 192, device="cuda", dtype=torch.bfloat16),
            dv=torch.empty(s, b, h, 128, device="cuda", dtype=torch.bfloat16),
            cos=torch.empty(s, 1, 1, 64, device="cuda", dtype=torch.bfloat16),
            sin=torch.empty(s, 1, 1, 64, device="cuda", dtype=torch.bfloat16),
        )
        names = ("_rowwise_data", "_rowwise_scale_inv", "_columnwise_data", "_columnwise_scale_inv")

        def fill(seed):
            torch.manual_seed(seed)
            for t in static.values():
                t.copy_(torch.randn_like(t))

        def step():
            q = static["q"].detach().requires_grad_(True)
            kv = static["kv"].detach().requires_grad_(True)
            kv_down = static["kv_down"].detach().requires_grad_(True)
            k_pos_emb = kv_down[..., 512:].unsqueeze(-2)
            cos, sin = static["cos"], static["sin"]
            query = mla_module._FusedQUpProjRoPEQuantForFusedAttn.apply(q, cos, sin, h)
            key, value = mla_module._FusedKVUpProjRoPEQuantForFusedAttn.apply(
                kv, k_pos_emb, cos, sin, h, 64, 128, 128
            )
            dq, dkv, dkv_down = torch.autograd.grad(
                [query, key, value], [q, kv, kv_down], [static["dq"], static["dk"], static["dv"]]
            )
            mxfp8 = (query, key, value, dq, dkv)
            return [getattr(t, n) for t in mxfp8 for n in names] + [dkv_down]

        fill(0)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                step()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graphed = step()
        for seed in (1, 2):
            fill(seed)
            graph.replay()
            eager = step()
            for i, (a, e) in enumerate(zip(graphed, eager)):
                assert torch.equal(a.view(torch.uint8), e.view(torch.uint8)), i


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(
    get_device_arch_version() not in (10, 11),
    reason="FlashAttention-4 loads whole latent pages on the split-KV path only on SM100/SM110",
)
class TestDynamicMLAUnwrittenLatentRows:
    """Unwritten rows of a request's last latent page must not reach the attention output.

    On SM100, FlashAttention-4 split-KV for (192, 128) head dims over at least 64 key tiles of
    128 lowers its key tile to 64 tokens, the latent page size, which selects the paged TMA
    path: it loads whole pages and multiplies the masked (zero) probabilities by the unwritten
    tail of a request's last page. A NaN there would make the output NaN, so newly acquired
    latent pages are zeroed. The step decodes one token of a long request A while request B
    prefills, on a latent pool filled with NaN or zeros before any request arrives. FA4's
    heuristic splits such a step with few query tiles; the test requests the split
    explicitly, so it pins the whole-page load whatever the heuristic picks.
    """

    max_sequence_length = 8448

    @pytest.fixture(scope="function", autouse=True)
    def setup_and_teardown(self, monkeypatch):
        import megatron.core.transformer.attention as attention_module

        assert attention_module.HAVE_FA4, "flash-attn-4 is required on SM100"
        flash_attn4_varlen_func = attention_module.flash_attn4_varlen_func
        self.paged_fa4_calls = 0

        def split_kv(*args, **kwargs):
            if kwargs.get("page_table") is not None:
                self.paged_fa4_calls += 1
            return flash_attn4_varlen_func(*args, **{**kwargs, "num_splits": 2})

        monkeypatch.setattr(attention_module, "flash_attn4_varlen_func", split_kv)
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        yield
        Utils.destroy_model_parallel()

    @staticmethod
    def _build_attention():
        from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_inference_stack_spec
        from megatron.core.transformer.spec_utils import build_module

        config = MLATransformerConfig(
            num_layers=1,
            hidden_size=1024,
            num_attention_heads=8,  # few query tiles, so FA4 splits the keys
            q_lora_rank=256,
            kv_lora_rank=512,
            qk_head_dim=128,
            qk_pos_emb_head_dim=64,
            v_head_dim=128,
            qk_layernorm=True,
            normalization="RMSNorm",
            add_bias_linear=False,
            transformer_impl="inference_optimized",
            rope_type="rope",
            bf16=True,
            params_dtype=torch.bfloat16,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            cache_mla_latents=True,
        )
        spec = hybrid_inference_stack_spec.submodules.mla_layer.submodules.self_attention
        attention = build_module(spec, config=config, layer_number=1, pp_layer_offset=0)
        assert isinstance(attention, MLASelfAttention)
        return attention.cuda().eval()

    def _mixed_step_output(self, attention, pool_fill, len_a, len_b):
        """Real-token rows of a step where A decodes one token and B prefills len_b tokens."""
        from megatron.core.inference.config import InferenceConfig
        from megatron.core.inference.contexts.dynamic_context import DynamicInferenceContext
        from megatron.core.inference.inference_request import DynamicInferenceRequest
        from megatron.core.inference.sampling_params import SamplingParams
        from megatron.core.inference.utils import InferenceMode

        context = DynamicInferenceContext(
            model_config=attention.config,
            inference_config=InferenceConfig(
                max_sequence_length=self.max_sequence_length,
                buffer_size_gb=0.03,
                paused_buffer_size_gb=0.002,
                block_size_tokens=64,
                max_tokens=self.max_sequence_length,
                max_requests=8,
                use_flashinfer_fused_rope=False,
                unified_memory_level=0,
            ),
        )
        context.memory_buffer.fill_(pool_fill)  # stale pool contents

        def add_request(request_id, length):
            context.add_request(
                DynamicInferenceRequest(
                    request_id=request_id,
                    prompt_tokens=torch.arange(1, length + 1, device="cpu") % 1000 + 1,
                    sampling_params=SamplingParams(num_tokens_to_generate=4, termination_id=-1),
                )
            )
            context.initialize_attention_state()

        def forward(seed):
            generator = torch.Generator(device="cuda").manual_seed(seed)
            hidden_states = torch.randn(
                context.padded_active_token_count,
                1,
                attention.config.hidden_size,
                generator=generator,
                device="cuda",
            ).to(torch.bfloat16)
            with torch.no_grad(), InferenceMode.active():
                output, _ = attention(hidden_states, attention_mask=None, inference_context=context)
            return output

        add_request(0, len_a)
        forward(seed=1)  # prefill A
        context.update_requests(
            active_requests_mask=torch.ones(1, dtype=torch.int32, device="cuda"),
            new_tokens=torch.tensor([5], device="cuda"),
        )
        add_request(1, len_b)
        assert not context.is_decode_only()
        assert int(context.cu_kv_lengths()[2]) == len_a + 1
        paged_fa4_calls = self.paged_fa4_calls
        output = forward(seed=2)[: 1 + len_b].float()
        assert self.paged_fa4_calls > paged_fa4_calls, "the mixed step must run paged FA4"
        return output

    def _assert_matches_zero_pool(self, len_a, len_b):
        attention = self._build_attention()
        clean = self._mixed_step_output(attention, 0.0, len_a, len_b)
        assert torch.isfinite(clean).all()
        stale = self._mixed_step_output(attention, float("nan"), len_a, len_b)
        assert torch.isfinite(stale).all(), "unwritten latent rows reached the output"
        torch.testing.assert_close(stale, clean, rtol=1e-2, atol=1e-2)

    def test_page_aligned_requests_ignore_stale_pool(self):
        # A ends exactly on a page boundary after its decode token; B fills one page.
        self._assert_matches_zero_pool(len_a=8255, len_b=64)

    def test_partial_last_page_ignores_stale_pool(self):
        # A's last page holds 2 of 64 rows after its decode token.
        self._assert_matches_zero_pool(len_a=8257, len_b=2)
