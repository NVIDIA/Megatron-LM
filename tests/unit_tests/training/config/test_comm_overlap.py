# Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from NVIDIA-NeMo/Megatron-Bridge under Apache-2.0.
# Source revision: 6c0946590e375b3ee207ca26352d768fd7479e14
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/6c0946590e375b3ee207ca26352d768fd7479e14/tests/unit_tests/training/test_comm_overlap.py
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/6c0946590e375b3ee207ca26352d768fd7479e14/tests/unit_tests/training/test_optimizer_distribution.py

"""Communication-overlap policy and propagation, without container lifecycle integration."""

import copy
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import megatron.training.config.comm_overlap as comm_overlap_module
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.optimizer import OptimizerConfig
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.enums import CudaGraphModule
from megatron.training.config.comm_overlap import (
    CommOverlapConfig,
    TransformerLayerTPOverlapCfg,
    _CommOverlapConfig,
    userbuffers_bf16_h100_h8192_tp4_mbs1_seqlen8192,
)
from megatron.training.models import (
    BertModelConfig,
    GPTModelConfig,
    HybridModelConfig,
    LLaVAModelConfig,
    MimoBuildConfig,
    T5ModelConfig,
)


@pytest.fixture(autouse=True)
def supported_overlap_dependencies(monkeypatch):
    # Test policy independently of installed TE/Torch versions. Individual tests
    # override these defaults when checking unavailable capabilities.
    monkeypatch.setattr(comm_overlap_module, "HAVE_TE", True)
    monkeypatch.setattr(comm_overlap_module, "is_te_min_version", lambda version: True)
    monkeypatch.setattr(comm_overlap_module, "is_torch_min_version", lambda version: True)


def _create_model_config(model_type, **kwargs):
    transformer = TransformerConfig(num_layers=8, hidden_size=128, num_attention_heads=4)
    # Apply requested states after construction so Core's constructor validation
    # does not intercept cases intended for CommOverlapConfig's own checks.
    for name, value in kwargs.items():
        if not hasattr(transformer, name):
            raise ValueError(f"Unknown transformer setting: {name}")
        setattr(transformer, name, value)
    if transformer.pipeline_model_parallel_size > 1:
        transformer.pipeline_dtype = torch.float32
    model_kwargs = {"encoder_num_layers": 8} if model_type is T5ModelConfig else {}
    return model_type(transformer=transformer, vocab_size=1024, seq_length=16, **model_kwargs)


def create_gpt_config(**kwargs):
    return _create_model_config(GPTModelConfig, **kwargs)


class TestCommOverlapConfig:
    def test_finalize(self):
        cfg = CommOverlapConfig(
            tp_comm_overlap=True,
            tp_comm_overlap_cfg=userbuffers_bf16_h100_h8192_tp4_mbs1_seqlen8192,
            tp_comm_bootstrap_backend="nccl",
            data_parallel_size=2,
        )
        cfg.finalize()

        assert cfg.tp_comm_overlap is True
        assert cfg.user_comm_overlap_cfg.tp_comm_overlap is True
        assert isinstance(
            cfg.user_comm_overlap_cfg.tp_comm_overlap_cfg, TransformerLayerTPOverlapCfg
        )

    def test_get_model_comm_overlap_cfgs_with_tp_disabled(self):
        comm_cfg = CommOverlapConfig(tp_comm_overlap=False, data_parallel_size=1)
        comm_cfg.finalize()
        model_cfg = create_gpt_config(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            sequence_parallel=False,
        )
        ddp_cfg = DistributedDataParallelConfig(use_distributed_optimizer=False)

        result = comm_cfg._get_model_comm_overlap_cfgs(model_cfg.transformer, ddp_cfg)
        assert result.tp_comm_overlap is False
        assert result.overlap_p2p_comm is False
        assert result.batch_p2p_comm is False

    @patch("megatron.training.config.comm_overlap.HAVE_TE", False)
    def test_get_model_comm_overlap_cfgs_no_te(self):
        comm_cfg = CommOverlapConfig(tp_comm_overlap=True, data_parallel_size=1)
        comm_cfg.finalize()
        model_cfg = create_gpt_config(
            tensor_model_parallel_size=4,
            pipeline_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            sequence_parallel=True,
            num_attention_heads=16,  # Must be divisible by TP size
        )
        ddp_cfg = DistributedDataParallelConfig(use_distributed_optimizer=False)

        with patch("megatron.training.config.comm_overlap.logger.warning") as mock_warning:
            result = comm_cfg._get_model_comm_overlap_cfgs(model_cfg.transformer, ddp_cfg)
            assert result.tp_comm_overlap is False
            mock_warning.assert_called_with(
                "Disabling tensor parallel communication overlap due to TE not detected."
            )

    def test_get_model_comm_overlap_cfgs_tp_size_too_small(self):
        comm_cfg = CommOverlapConfig(tp_comm_overlap=True, data_parallel_size=1)
        comm_cfg.finalize()
        model_cfg = create_gpt_config(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            sequence_parallel=False,  # Cannot use sequence_parallel with TP size 1
        )
        ddp_cfg = DistributedDataParallelConfig(use_distributed_optimizer=False)

        with patch("megatron.training.config.comm_overlap.logger.warning") as mock_warning:
            result = comm_cfg._get_model_comm_overlap_cfgs(model_cfg.transformer, ddp_cfg)
            assert result.tp_comm_overlap is False
            mock_warning.assert_called_with(
                "Disabling tensor parallel communication overlap due to TP size < 2."
            )

    def test_get_model_comm_overlap_cfgs_no_sequence_parallel(self):
        comm_cfg = CommOverlapConfig(tp_comm_overlap=True, data_parallel_size=1)
        comm_cfg.finalize()
        model_cfg = create_gpt_config(
            tensor_model_parallel_size=4,
            pipeline_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            sequence_parallel=False,
            num_attention_heads=16,  # Must be divisible by TP size
        )
        ddp_cfg = DistributedDataParallelConfig(use_distributed_optimizer=False)
        with patch("megatron.training.config.comm_overlap.logger.warning") as mock_warning:
            result = comm_cfg._get_model_comm_overlap_cfgs(model_cfg.transformer, ddp_cfg)
            assert result.tp_comm_overlap is False
            mock_warning.assert_called_with(
                "Disabling tensor parallel communication overlap due to sequence_parallel=False."
            )

    def test_get_model_comm_overlap_cfgs_pp_with_vp(self):
        comm_cfg = CommOverlapConfig(tp_comm_overlap=False, data_parallel_size=1)
        comm_cfg.finalize()
        model_cfg = create_gpt_config(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=4,
            virtual_pipeline_model_parallel_size=2,
            sequence_parallel=False,
        )
        ddp_cfg = DistributedDataParallelConfig(use_distributed_optimizer=False)
        result = comm_cfg._get_model_comm_overlap_cfgs(model_cfg.transformer, ddp_cfg)
        assert result.overlap_p2p_comm is True
        assert result.batch_p2p_comm is False

    def test_get_model_comm_overlap_cfgs_pp_without_vp(self):
        comm_cfg = CommOverlapConfig(tp_comm_overlap=False, data_parallel_size=1)
        comm_cfg.finalize()
        model_cfg = create_gpt_config(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=4,
            virtual_pipeline_model_parallel_size=1,
            sequence_parallel=False,
        )
        ddp_cfg = DistributedDataParallelConfig(use_distributed_optimizer=False)
        result = comm_cfg._get_model_comm_overlap_cfgs(model_cfg.transformer, ddp_cfg)
        assert result.overlap_p2p_comm is False
        assert result.batch_p2p_comm is True

    def test_get_optimizer_overlap_cfgs_dp_enabled(self):
        comm_cfg = CommOverlapConfig(tp_comm_overlap=False, data_parallel_size=4)
        comm_cfg.finalize()
        model_cfg = create_gpt_config(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            sequence_parallel=False,
        )

        result = comm_cfg._get_optimizer_overlap_cfgs(model_cfg.transformer)
        assert result.bucket_size == 128 * 1024 * 1024
        assert result.overlap_grad_reduce is True
        assert result.overlap_param_gather is True
        assert result.overlap_param_gather_with_optimizer_step is False
        assert result.align_param_gather is False

    def test_get_optimizer_overlap_cfgs_dp_disabled(self):
        comm_cfg = CommOverlapConfig(tp_comm_overlap=False, data_parallel_size=1)
        comm_cfg.finalize()
        model_cfg = create_gpt_config(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            sequence_parallel=False,
        )

        result = comm_cfg._get_optimizer_overlap_cfgs(model_cfg.transformer)
        assert result.bucket_size is None
        assert result.overlap_grad_reduce is False
        assert result.overlap_param_gather is False

    def test_get_optimizer_overlap_cfgs_with_pp_vp(self):
        comm_cfg = CommOverlapConfig(tp_comm_overlap=False, data_parallel_size=4)
        comm_cfg.finalize()
        model_cfg = create_gpt_config(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=4,
            virtual_pipeline_model_parallel_size=2,
            sequence_parallel=False,
        )

        result = comm_cfg._get_optimizer_overlap_cfgs(model_cfg.transformer)
        assert result.align_param_gather is True

    def test_apply_cfgs(self):
        comm_cfg = CommOverlapConfig(tp_comm_overlap=False, data_parallel_size=1)
        comm_cfg.finalize()

        src_cfg = _CommOverlapConfig(
            tp_comm_overlap=True, overlap_p2p_comm=True, batch_p2p_comm=False, bucket_size=1024
        )

        dest_cfg = SimpleNamespace(
            tp_comm_overlap=False, overlap_p2p_comm=False, batch_p2p_comm=True, bucket_size=0
        )

        comm_cfg._apply_cfgs(src_cfg, dest_cfg)

        assert dest_cfg.tp_comm_overlap is True
        assert dest_cfg.overlap_p2p_comm is True
        assert dest_cfg.batch_p2p_comm is False
        assert dest_cfg.bucket_size == 1024
        assert not hasattr(dest_cfg, "overlap_grad_reduce")

    def test_override_user_cfgs(self):
        user_cfg = _CommOverlapConfig(tp_comm_overlap=True, overlap_p2p_comm=True, bucket_size=2048)

        comm_cfg = CommOverlapConfig(tp_comm_overlap=False, data_parallel_size=1)
        comm_cfg.finalize()
        comm_cfg.user_comm_overlap_cfg = user_cfg

        default_cfg = _CommOverlapConfig(
            tp_comm_overlap=False, overlap_p2p_comm=False, batch_p2p_comm=True, bucket_size=1024
        )

        result = comm_cfg._override_user_cfgs(default_cfg)

        assert result.tp_comm_overlap is True  # Overridden by user
        assert result.overlap_p2p_comm is True  # Overridden by user
        assert result.batch_p2p_comm is True  # Not overridden (user didn't specify)
        assert result.bucket_size == 2048  # Overridden by user

    @pytest.mark.parametrize(
        "model_type",
        [
            GPTModelConfig,
            HybridModelConfig,
            BertModelConfig,
            T5ModelConfig,
            LLaVAModelConfig,
            MimoBuildConfig,
        ],
    )
    def test_setup_method_complete(self, model_type):
        tp_overlap_cfg = userbuffers_bf16_h100_h8192_tp4_mbs1_seqlen8192
        comm_cfg = CommOverlapConfig(
            tp_comm_overlap=True,
            tp_comm_overlap_cfg=tp_overlap_cfg,
            tp_comm_bootstrap_backend="gloo",
            overlap_p2p_comm=True,
            data_parallel_size=4,
        )
        comm_cfg.finalize()

        model_cfg = _create_model_config(
            model_type,
            tensor_model_parallel_size=4,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            sequence_parallel=True,
            num_attention_heads=16,  # Must be divisible by TP size
        )

        optimizer_cfg = OptimizerConfig()
        ddp_cfg = DistributedDataParallelConfig(use_distributed_optimizer=True)

        with patch("torch.cuda.get_device_capability", return_value=(9, 0)):
            with patch.dict(os.environ, {}, clear=True):
                comm_cfg.setup(model_cfg, optimizer_cfg, ddp_cfg)

        # Check model config was updated
        assert model_cfg.transformer.tp_comm_overlap is True
        assert isinstance(model_cfg.tp_comm_overlap_cfg, dict)
        assert model_cfg.transformer.tp_comm_bootstrap_backend == "gloo"
        assert "tp_comm_bootstrap_backend" not in vars(model_cfg)

        assert optimizer_cfg.overlap_param_gather is True
        assert model_cfg.transformer.overlap_p2p_comm is True
        assert (
            model_cfg.tp_comm_overlap_cfg["qkv_dgrad"]["num_sm"] == tp_overlap_cfg.qkv_dgrad.num_sm
        )

        # Check DDP config was updated
        assert ddp_cfg.overlap_grad_reduce is True
        assert ddp_cfg.bucket_size == 128 * 1024 * 1024

    @pytest.mark.parametrize(
        "model_type",
        [
            GPTModelConfig,
            HybridModelConfig,
            BertModelConfig,
            T5ModelConfig,
            LLaVAModelConfig,
            MimoBuildConfig,
        ],
    )
    def test_setup_with_tp_disabled(self, model_type):
        comm_cfg = CommOverlapConfig(tp_comm_overlap=False, data_parallel_size=2)
        comm_cfg.finalize()

        model_cfg = _create_model_config(
            model_type,
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            sequence_parallel=True,
            num_attention_heads=16,  # Must be divisible by TP size
        )

        model_cfg.tp_comm_overlap_cfg = {"qkv_fprop": {"num_sm": 8}}
        model_cfg.transformer.tp_comm_overlap = True
        optimizer_cfg = OptimizerConfig()
        ddp_cfg = DistributedDataParallelConfig(use_distributed_optimizer=True)

        with patch("torch.cuda.get_device_capability", return_value=(8, 0)):
            with patch.dict(os.environ, {}, clear=True):
                comm_cfg.setup(model_cfg, optimizer_cfg, ddp_cfg)

        # Check configs were updated appropriately
        assert model_cfg.transformer.tp_comm_overlap is False
        assert model_cfg.tp_comm_overlap_cfg is None

        assert optimizer_cfg.overlap_param_gather is True
        assert ddp_cfg.overlap_param_gather is True
        assert ddp_cfg.overlap_grad_reduce is True

    def test_setup_without_distributed_optimizer(self):
        comm_cfg = CommOverlapConfig(tp_comm_overlap=False, data_parallel_size=4)
        comm_cfg.finalize()

        model_cfg = create_gpt_config(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            sequence_parallel=False,
        )

        optimizer_cfg = OptimizerConfig()
        ddp_cfg = DistributedDataParallelConfig(use_distributed_optimizer=False)

        # Store original values
        original_optimizer = copy.deepcopy(optimizer_cfg)
        original_ddp = copy.deepcopy(ddp_cfg)

        with patch("torch.cuda.get_device_capability", return_value=(8, 0)):
            comm_cfg.setup(model_cfg, optimizer_cfg, ddp_cfg)

        # Check that optimizer config was NOT updated
        assert optimizer_cfg == original_optimizer
        assert ddp_cfg == original_ddp

    def test_user_override_pp_overlap(self):
        comm_cfg = CommOverlapConfig(
            tp_comm_overlap=False,
            overlap_p2p_comm=False,  # User explicitly sets to False
            batch_p2p_comm=False,  # User explicitly sets to False
            data_parallel_size=1,
        )
        comm_cfg.finalize()
        ddp_cfg = DistributedDataParallelConfig(use_distributed_optimizer=False)

        model_cfg = create_gpt_config(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=4,
            virtual_pipeline_model_parallel_size=2,
            sequence_parallel=False,
        )

        result = comm_cfg._get_model_comm_overlap_cfgs(model_cfg.transformer, ddp_cfg)
        # Even though PP > 1 and VP > 1, user override should take precedence
        assert result.overlap_p2p_comm is False
        assert result.batch_p2p_comm is False

    def test_tp_overlap_config_conversion_to_dict(self):
        tp_overlap_cfg = userbuffers_bf16_h100_h8192_tp4_mbs1_seqlen8192
        comm_cfg = CommOverlapConfig(
            tp_comm_overlap=True, tp_comm_overlap_cfg=tp_overlap_cfg, data_parallel_size=1
        )
        comm_cfg.finalize()

        model_cfg = create_gpt_config(
            tensor_model_parallel_size=4,
            pipeline_model_parallel_size=1,
            sequence_parallel=True,
            num_attention_heads=16,
        )

        optimizer_cfg = OptimizerConfig()
        ddp_cfg = DistributedDataParallelConfig(use_distributed_optimizer=False)

        with patch("torch.cuda.get_device_capability", return_value=(9, 0)):
            with patch("megatron.training.config.comm_overlap.HAVE_TE", True):
                comm_cfg.setup(model_cfg, optimizer_cfg, ddp_cfg)

        # Check that tp_comm_overlap_cfg was converted to dict
        assert isinstance(model_cfg.tp_comm_overlap_cfg, dict)
        assert "qkv_dgrad" in model_cfg.tp_comm_overlap_cfg
        assert "proj_fprop" in model_cfg.tp_comm_overlap_cfg

        # Check that None values were filtered out (TE expectation)
        for key, value in model_cfg.tp_comm_overlap_cfg.items():
            assert (
                value is not None
            ), f"Found None value for key '{key}' - should have been filtered out"

    @patch("megatron.training.config.comm_overlap.HAVE_TE", True)
    def test_tp_overlap_with_no_config_provided(self):
        """Test that TP overlap handles the case when no tp_comm_overlap_cfg is provided."""
        # Create CommOverlapConfig with tp_comm_overlap=True but no tp_comm_overlap_cfg
        comm_cfg = CommOverlapConfig(tp_comm_overlap=True, data_parallel_size=1)
        comm_cfg.finalize()

        model_cfg = create_gpt_config(
            tensor_model_parallel_size=4,
            pipeline_model_parallel_size=1,
            sequence_parallel=True,
            num_attention_heads=16,
        )

        optimizer_cfg = OptimizerConfig()
        ddp_cfg = DistributedDataParallelConfig(use_distributed_optimizer=False)

        with patch("torch.cuda.get_device_capability", return_value=(9, 0)):
            with patch("megatron.training.config.comm_overlap.logger.warning") as mock_warning:
                comm_cfg.setup(model_cfg, optimizer_cfg, ddp_cfg)

                # Check that warning was logged for missing tp_comm_overlap_cfg
                mock_warning.assert_called_with(
                    "Tensor parallel overlap: No overlap config provided. "
                    "Initializing TP comm overlap with the default config."
                )

        # Check that model config was updated correctly
        assert model_cfg.tp_comm_overlap is True
        assert model_cfg.tp_comm_overlap_cfg is None
        assert model_cfg.tp_comm_bootstrap_backend == "nccl"

    def test_tp_overlap_config_filters_none_values(self):
        """Test that None values are filtered from tp_comm_overlap_cfg dict."""
        tp_cfg = copy.deepcopy(userbuffers_bf16_h100_h8192_tp4_mbs1_seqlen8192)
        tp_cfg.qkv_wgrad = None
        tp_cfg.fc1_wgrad = None
        comm_cfg = CommOverlapConfig(
            tp_comm_overlap=True, tp_comm_overlap_cfg=tp_cfg, data_parallel_size=1
        )
        comm_cfg.finalize()

        model_cfg = create_gpt_config(
            tensor_model_parallel_size=4,
            pipeline_model_parallel_size=1,
            sequence_parallel=True,
            num_attention_heads=16,
        )

        optimizer_cfg = OptimizerConfig()
        ddp_cfg = DistributedDataParallelConfig(use_distributed_optimizer=False)

        with patch("torch.cuda.get_device_capability", return_value=(9, 0)):
            comm_cfg.setup(model_cfg, optimizer_cfg, ddp_cfg)

        # Check that config was converted to dict and None values filtered
        assert isinstance(model_cfg.tp_comm_overlap_cfg, dict)
        expected_keys = {"qkv_dgrad", "proj_fprop"}
        filtered_keys = {"qkv_wgrad", "fc1_wgrad"}

        # Check that valid keys are present
        for key in expected_keys:
            assert key in model_cfg.tp_comm_overlap_cfg
            assert model_cfg.tp_comm_overlap_cfg[key] is not None

        # Check that None value keys are filtered out
        for key in filtered_keys:
            assert key not in model_cfg.tp_comm_overlap_cfg

    @pytest.mark.parametrize("mtp_num_layers", [None, 0, 1])
    def test_moe_ep_overlap_config_validation(self, mtp_num_layers):
        comm_cfg = CommOverlapConfig(
            tp_comm_overlap=False, data_parallel_size=1, overlap_moe_expert_parallel_comm=True
        )
        comm_cfg.finalize()

        # Minimal valid config to pass MOE EP overlap assertions
        model_cfg = create_gpt_config(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            sequence_parallel=False,
            expert_model_parallel_size=2,
            num_moe_experts=2,
            moe_token_dispatcher_type="alltoall",
            bf16=True,
            fp16=False,
            recompute_granularity=None,
            recompute_method=None,
            recompute_num_layers=None,
            moe_shared_expert_overlap=False,
            mtp_num_layers=mtp_num_layers,
            add_bias_linear=False,
        )

        ddp_cfg = DistributedDataParallelConfig(use_distributed_optimizer=False)

        with patch("megatron.training.config.comm_overlap.is_torch_min_version", return_value=True):
            result = comm_cfg._get_model_comm_overlap_cfgs(model_cfg.transformer, ddp_cfg)

        assert result.overlap_moe_expert_parallel_comm is True

    def test_moe_ep_overlap_rejects_moe_in_recompute_modules(self):
        comm_cfg = CommOverlapConfig(
            tp_comm_overlap=False, data_parallel_size=1, overlap_moe_expert_parallel_comm=True
        )
        comm_cfg.finalize()

        model_cfg = create_gpt_config(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            sequence_parallel=False,
            expert_model_parallel_size=2,
            num_moe_experts=2,
            moe_token_dispatcher_type="alltoall",
            bf16=True,
            fp16=False,
            recompute_granularity="selective",
            recompute_method=None,
            recompute_num_layers=None,
            recompute_modules=["moe"],
            moe_shared_expert_overlap=False,
            mtp_num_layers=None,
            add_bias_linear=False,
        )
        ddp_cfg = DistributedDataParallelConfig(use_distributed_optimizer=False)

        with (
            patch("megatron.training.config.comm_overlap.is_torch_min_version", return_value=True),
            pytest.raises(AssertionError, match="moe in recompute_modules"),
        ):
            comm_cfg._get_model_comm_overlap_cfgs(model_cfg.transformer, ddp_cfg)

    def test_delay_wgrad_config_validation(self):
        """delay_wgrad_compute passes when TE and EP overlap conditions are met."""
        comm_cfg = CommOverlapConfig(
            tp_comm_overlap=False,
            data_parallel_size=1,
            delay_wgrad_compute=True,
            overlap_moe_expert_parallel_comm=True,
        )
        comm_cfg.finalize()

        model_cfg = create_gpt_config(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            sequence_parallel=False,
            expert_model_parallel_size=2,
            num_moe_experts=2,
            moe_token_dispatcher_type="alltoall",
            bf16=True,
            add_bias_linear=False,
        )

        ddp_cfg = DistributedDataParallelConfig(use_distributed_optimizer=False)

        with patch("megatron.training.config.comm_overlap.is_te_min_version", return_value=True):
            result = comm_cfg._get_model_comm_overlap_cfgs(model_cfg.transformer, ddp_cfg)
            assert result.delay_wgrad_compute is True

    def test_delay_wgrad_config_validation_with_overlap_grad_reduce(self):
        """delay_wgrad_compute passes when TE and EP overlap conditions are met."""
        comm_cfg = CommOverlapConfig(
            tp_comm_overlap=False,
            data_parallel_size=1,
            delay_wgrad_compute=True,
            overlap_moe_expert_parallel_comm=True,
        )
        comm_cfg.finalize()

        model_cfg = create_gpt_config(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            sequence_parallel=False,
            expert_model_parallel_size=2,
            num_moe_experts=2,
            moe_token_dispatcher_type="alltoall",
            bf16=True,
            add_bias_linear=False,
            gradient_accumulation_fusion=True,
        )

        ddp_cfg = DistributedDataParallelConfig(
            use_distributed_optimizer=True, overlap_grad_reduce=True
        )

        with patch("megatron.training.config.comm_overlap.is_te_min_version", return_value=True):
            result = comm_cfg._get_model_comm_overlap_cfgs(model_cfg.transformer, ddp_cfg)
            assert result.delay_wgrad_compute is True

    def test_delay_wgrad_requires_ep_overlap(self):
        """delay_wgrad_compute requires EP overlap to be enabled."""
        comm_cfg = CommOverlapConfig(
            tp_comm_overlap=False,
            data_parallel_size=1,
            delay_wgrad_compute=True,
            overlap_moe_expert_parallel_comm=False,
        )
        comm_cfg.finalize()

        model_cfg = create_gpt_config(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            sequence_parallel=False,
            expert_model_parallel_size=2,
            num_moe_experts=2,
            moe_token_dispatcher_type="alltoall",
            bf16=True,
            add_bias_linear=False,
        )
        ddp_cfg = DistributedDataParallelConfig(use_distributed_optimizer=False)

        with patch("megatron.training.config.comm_overlap.is_te_min_version", return_value=True):
            with pytest.raises(
                AssertionError, match="overlap_moe_expert_parallel_comm is required"
            ):
                comm_cfg._get_model_comm_overlap_cfgs(model_cfg.transformer, ddp_cfg)

    def test_delay_wgrad_cuda_graph_attn_requires_grad_accum_fusion(self):
        """CUDA graph attn scope with delay_wgrad_compute requires gradient_accumulation_fusion."""
        comm_cfg = CommOverlapConfig(
            tp_comm_overlap=False,
            data_parallel_size=1,
            delay_wgrad_compute=True,
            overlap_moe_expert_parallel_comm=True,
        )
        comm_cfg.finalize()

        model_cfg = create_gpt_config(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            sequence_parallel=False,
            expert_model_parallel_size=2,
            num_moe_experts=2,
            moe_token_dispatcher_type="alltoall",
            bf16=True,
            add_bias_linear=False,
            add_qkv_bias=False,
            gradient_accumulation_fusion=False,
        )
        model_cfg.transformer.cuda_graph_modules = [CudaGraphModule.attn]
        ddp_cfg = DistributedDataParallelConfig(use_distributed_optimizer=False)

        with (
            patch("megatron.training.config.comm_overlap.is_torch_min_version", return_value=True),
            patch("megatron.training.config.comm_overlap.is_te_min_version", return_value=True),
            pytest.raises(AssertionError, match="gradient_accumulation_fusion"),
        ):
            comm_cfg._get_model_comm_overlap_cfgs(model_cfg.transformer, ddp_cfg)

    def test_delay_wgrad_cuda_graph_attn_rejects_attention_bias(self):
        """CUDA graph attn scope with delay_wgrad_compute rejects attention bias."""
        comm_cfg = CommOverlapConfig(
            tp_comm_overlap=False,
            data_parallel_size=1,
            delay_wgrad_compute=True,
            overlap_moe_expert_parallel_comm=True,
        )
        comm_cfg.finalize()

        model_cfg = create_gpt_config(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            sequence_parallel=False,
            expert_model_parallel_size=2,
            num_moe_experts=2,
            moe_token_dispatcher_type="alltoall",
            bf16=True,
            add_bias_linear=True,
            add_qkv_bias=False,
            gradient_accumulation_fusion=True,
        )
        model_cfg.transformer.cuda_graph_modules = [CudaGraphModule.attn]
        ddp_cfg = DistributedDataParallelConfig(use_distributed_optimizer=False)

        with (
            patch("megatron.training.config.comm_overlap.is_torch_min_version", return_value=True),
            patch("megatron.training.config.comm_overlap.is_te_min_version", return_value=True),
            pytest.raises(AssertionError, match="attention bias"),
        ):
            comm_cfg._get_model_comm_overlap_cfgs(model_cfg.transformer, ddp_cfg)

    def test_delay_wgrad_cuda_graph_attn_validation_passes_with_supported_settings(self):
        """CUDA graph attn scope should pass delay_wgrad validation when all constraints are met."""
        comm_cfg = CommOverlapConfig(
            tp_comm_overlap=False,
            data_parallel_size=1,
            delay_wgrad_compute=True,
            overlap_moe_expert_parallel_comm=True,
        )
        comm_cfg.finalize()

        model_cfg = create_gpt_config(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            sequence_parallel=False,
            expert_model_parallel_size=2,
            num_moe_experts=2,
            moe_token_dispatcher_type="alltoall",
            bf16=True,
            add_bias_linear=False,
            add_qkv_bias=False,
            gradient_accumulation_fusion=True,
        )
        model_cfg.transformer.cuda_graph_modules = [CudaGraphModule.attn]
        ddp_cfg = DistributedDataParallelConfig(use_distributed_optimizer=False)

        with (
            patch("megatron.training.config.comm_overlap.is_torch_min_version", return_value=True),
            patch("megatron.training.config.comm_overlap.is_te_min_version", return_value=True),
        ):
            result = comm_cfg._get_model_comm_overlap_cfgs(model_cfg.transformer, ddp_cfg)
            assert result.delay_wgrad_compute is True


@pytest.mark.parametrize("name,layerwise", [("dist_muon", False), ("muon", True)])
@pytest.mark.parametrize("overlap", [False, True])
def test_layerwise_overlap_configuration(name, layerwise, overlap):
    provider = create_gpt_config(num_layers=2, hidden_size=128, num_attention_heads=4)
    optimizer = OptimizerConfig(optimizer=name, use_layer_wise_distributed_optimizer=layerwise)
    ddp = DistributedDataParallelConfig(
        use_distributed_optimizer=False, overlap_param_gather=not overlap
    )
    comm = CommOverlapConfig(
        tp_comm_overlap=False,
        data_parallel_size=2,
        overlap_param_gather=overlap,
        overlap_grad_reduce=overlap,
    )
    comm.finalize()
    comm.setup(provider, optimizer, ddp)
    assert ddp.overlap_param_gather is overlap
    assert optimizer.overlap_param_gather is overlap
    assert ddp.overlap_grad_reduce is overlap


@pytest.mark.parametrize(
    "name,dp_size,grad_overlap,gather_override,expected_gather",
    [
        ("muon", 2, False, None, False),
        ("dist_muon", 2, False, None, False),
        ("soap", 2, False, None, False),
        ("muon", 2, True, None, True),
        ("muon", 1, True, None, False),
        ("muon", 2, True, False, False),
        ("muon", 2, False, True, True),
    ],
)
def test_layerwise_gather_defaults_require_gradient_overlap(
    name, dp_size, grad_overlap, gather_override, expected_gather
):
    optimizer = OptimizerConfig(optimizer=name, use_layer_wise_distributed_optimizer=True)
    ddp = DistributedDataParallelConfig(overlap_grad_reduce=grad_overlap)
    comm = CommOverlapConfig(
        tp_comm_overlap=False, data_parallel_size=dp_size, overlap_param_gather=gather_override
    )
    comm.finalize()
    comm.setup(create_gpt_config(), optimizer, ddp)

    assert ddp.overlap_grad_reduce is grad_overlap
    assert ddp.overlap_param_gather is expected_gather
    assert optimizer.overlap_param_gather is expected_gather
    if gather_override is True and not grad_overlap:
        with pytest.raises(AssertionError, match="overlap-grad-reduce"):
            optimizer.validate_run(ddp_config=ddp, use_torch_fsdp2=False, ckpt_format="torch_dist")
    else:
        optimizer.validate_run(ddp_config=ddp, use_torch_fsdp2=False, ckpt_format="torch_dist")


@pytest.mark.parametrize(
    "name,source",
    [
        (name, source)
        for name in ("muon", "dist_muon", "adaptive_muon", "soap", "lion", "adam", "sgd")
        for source in ("optimizer", "ddp", "layerwise")
        if source != "layerwise" or name not in ("adam", "sgd")
    ],
)
@pytest.mark.parametrize("dp_size", [1, 8])
@pytest.mark.parametrize("ddp_bucket", [None, 40000000])
@pytest.mark.parametrize("bucket_override", [None, 16000000])
def test_overlap_bucket_policy(name, source, dp_size, ddp_bucket, bucket_override):
    """LayerWise retains Core/DDP buckets; ordinary DistOpt applies its overlap preset."""
    ordinary = name in ("adam", "sgd")
    optimizer = OptimizerConfig(
        optimizer=name,
        use_distributed_optimizer=source == "optimizer",
        use_layer_wise_distributed_optimizer=source == "layerwise",
    )
    ddp = DistributedDataParallelConfig(
        use_distributed_optimizer=source == "ddp", bucket_size=ddp_bucket
    )
    overlap = CommOverlapConfig(
        tp_comm_overlap=False, data_parallel_size=dp_size, bucket_size=bucket_override
    )
    overlap.finalize()
    model = create_gpt_config(num_layers=2, hidden_size=128, num_attention_heads=4)
    overlap.setup(model, optimizer, ddp)
    expected = (128 * 1024 * 1024 if dp_size > 1 else None) if ordinary else ddp_bucket
    assert ddp.bucket_size == (bucket_override if bucket_override is not None else expected)


@pytest.mark.parametrize("name", ["adam", "sgd", "muon"])
@pytest.mark.parametrize("resolved", [False, True])
def test_overlap_preserves_num_buckets_policy(name, resolved):
    optimizer = OptimizerConfig(optimizer=name, use_distributed_optimizer=True)
    ddp = DistributedDataParallelConfig(num_buckets=4, overlap_grad_reduce=True)
    if resolved:
        ddp.resolve_bucket_size(num_parameters=8000, data_parallel_size=2)
    overlap = CommOverlapConfig(tp_comm_overlap=False, data_parallel_size=2)
    overlap.finalize()

    overlap.setup(create_gpt_config(), optimizer, ddp)

    assert ddp.num_buckets == 4
    assert ddp.bucket_size == (2000 if resolved else None)
    ddp.resolve_bucket_size(num_parameters=16000, data_parallel_size=2)
    assert ddp.bucket_size == 4000


@pytest.mark.parametrize("resolved", [False, True])
def test_overlap_rejects_explicit_bucket_size_with_num_buckets(resolved):
    optimizer = OptimizerConfig(use_distributed_optimizer=True)
    ddp = DistributedDataParallelConfig(num_buckets=4, overlap_grad_reduce=True)
    if resolved:
        ddp.resolve_bucket_size(num_parameters=8000, data_parallel_size=2)
    overlap = CommOverlapConfig(tp_comm_overlap=False, data_parallel_size=2, bucket_size=2000)
    overlap.finalize()

    with pytest.raises(ValueError, match="ddp.num_buckets and comm_overlap.bucket_size"):
        overlap.setup(create_gpt_config(), optimizer, ddp)


@pytest.mark.parametrize("bucket_override,expected", [(None, 128 * 1024 * 1024), (2000, 2000)])
def test_overlap_bucket_size_survives_ddp_resolution(bucket_override, expected):
    optimizer = OptimizerConfig(use_distributed_optimizer=True)
    ddp = DistributedDataParallelConfig()
    overlap = CommOverlapConfig(
        tp_comm_overlap=False, data_parallel_size=2, bucket_size=bucket_override
    )
    overlap.finalize()

    overlap.setup(create_gpt_config(), optimizer, ddp)
    ddp.resolve_bucket_size(num_parameters=16000, data_parallel_size=2)

    assert ddp.bucket_size == expected


@pytest.mark.parametrize("name", ["muon", "dist_muon"])
@pytest.mark.parametrize("overlap_grad_reduce", [False, True])
def test_layerwise_explicit_gradient_overlap_is_honored(name, overlap_grad_reduce):
    optimizer = OptimizerConfig(optimizer=name, use_layer_wise_distributed_optimizer=True)
    ddp = DistributedDataParallelConfig(overlap_grad_reduce=not overlap_grad_reduce)
    overlap = CommOverlapConfig(
        tp_comm_overlap=False, data_parallel_size=8, overlap_grad_reduce=overlap_grad_reduce
    )
    overlap.finalize()
    overlap.setup(
        create_gpt_config(num_layers=2, hidden_size=128, num_attention_heads=4), optimizer, ddp
    )
    assert ddp.overlap_grad_reduce is overlap_grad_reduce


@pytest.mark.parametrize(
    "name,source",
    [
        (name, source)
        for name in ("muon", "dist_muon", "adaptive_muon", "soap", "lion", "adam", "sgd")
        for source in ("optimizer", "ddp", "layerwise")
        if source != "layerwise" or name not in ("adam", "sgd")
    ],
)
@pytest.mark.parametrize("dp_size,cp_size", [(1, 1), (1, 2), (8, 1)])
@pytest.mark.parametrize("ddp_overlap", [False, True])
@pytest.mark.parametrize("overlap_override", [None, False, True])
def test_gradient_overlap_preserves_layerwise_defaults(
    name, source, dp_size, cp_size, ddp_overlap, overlap_override
):
    """DP1 can still reduce across CP ranks; unset LayerWise options retain DDP settings."""
    optimizer = OptimizerConfig(
        optimizer=name,
        use_distributed_optimizer=source == "optimizer",
        use_layer_wise_distributed_optimizer=source == "layerwise",
    )
    ddp = DistributedDataParallelConfig(
        use_distributed_optimizer=source == "ddp", overlap_grad_reduce=ddp_overlap
    )
    overlap = CommOverlapConfig(
        tp_comm_overlap=False, data_parallel_size=dp_size, overlap_grad_reduce=overlap_override
    )
    overlap.finalize()
    model = create_gpt_config(
        num_layers=2, hidden_size=128, num_attention_heads=4, context_parallel_size=cp_size
    )
    overlap.setup(model, optimizer, ddp)
    expected = dp_size > 1 if name in ("adam", "sgd") else ddp_overlap
    assert ddp.overlap_grad_reduce is (expected if overlap_override is None else overlap_override)


@pytest.mark.parametrize(
    "overrides,error",
    [
        pytest.param({}, None, id="full-uniform"),
        pytest.param({"mtp_num_layers": 1}, None, id="full-uniform-mtp"),
        pytest.param(
            {
                "mtp_num_layers": 2,
                "recompute_granularity": None,
                "recompute_method": None,
                "recompute_num_layers": None,
            },
            None,
            id="multiple-mtp",
        ),
        pytest.param({"hidden_dropout": 0.1}, "dropout", id="hidden-dropout"),
        pytest.param({"attention_dropout": 0.1}, "dropout", id="attention-dropout"),
        pytest.param({"cuda_graph_impl": "full_iteration"}, "graph", id="full-graphs"),
        pytest.param(
            {"mtp_num_layers": 1, "recompute_num_layers": 2},
            "recompute_num_layers",
            id="mtp-segment-size",
        ),
        pytest.param({"mtp_num_layers": 2}, "full recompute", id="multiple-mtp-full"),
        pytest.param(
            {
                "mtp_num_layers": 2,
                "mtp_use_repeated_layer": True,
                "recompute_granularity": None,
                "recompute_method": None,
                "recompute_num_layers": None,
            },
            None,
            id="repeated-mtp",
        ),
        pytest.param(
            {
                "mtp_num_layers": 2,
                "mtp_use_repeated_layer": True,
                "fine_grained_activation_offloading": True,
                "offload_modules": ["core_attn"],
                "recompute_granularity": None,
                "recompute_method": None,
                "recompute_num_layers": None,
            },
            "support fine_grained_activation_offloading",
            id="repeated-mtp-offloading",
        ),
        pytest.param(
            {
                "mtp_num_layers": 2,
                "mtp_hsm": True,
                "recompute_granularity": None,
                "recompute_method": None,
                "recompute_num_layers": None,
            },
            "mtp_hsm",
            id="mtp-hidden-mixing",
        ),
    ],
)
def test_ep_overlap_recompute_and_mtp_match_core(monkeypatch, overrides, error):
    # Exercise Core's real constructor as the reference, not a mocked validator.
    monkeypatch.setattr(
        "megatron.core.transformer.transformer_config.is_torch_min_version", lambda _: True
    )
    settings = dict(
        num_layers=8,
        hidden_size=128,
        num_attention_heads=4,
        expert_model_parallel_size=2,
        num_moe_experts=2,
        moe_token_dispatcher_type="alltoall",
        bf16=True,
        params_dtype=torch.bfloat16,
        add_bias_linear=False,
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=1,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )
    settings.update(overrides)
    comm = CommOverlapConfig(tp_comm_overlap=False, overlap_moe_expert_parallel_comm=True)
    comm.finalize()
    model = create_gpt_config(**settings)
    ddp = DistributedDataParallelConfig()
    if error is None:
        core = TransformerConfig(**settings, overlap_moe_expert_parallel_comm=True)
        comm.setup(model, OptimizerConfig(), ddp)
        assert core.overlap_moe_expert_parallel_comm is True
        assert model.transformer.overlap_moe_expert_parallel_comm is True
    else:
        with pytest.raises((AssertionError, ValueError), match=error):
            TransformerConfig(**settings, overlap_moe_expert_parallel_comm=True)
        with pytest.raises(AssertionError, match=error):
            comm.setup(model, OptimizerConfig(), ddp)


def test_ep_overlap_repeated_mtp_rejects_delay_wgrad_from_comm_config():
    """delay_wgrad_compute reaches the model only in setup, after Core validation ran."""
    model = create_gpt_config(
        num_layers=8,
        hidden_size=128,
        num_attention_heads=4,
        expert_model_parallel_size=2,
        num_moe_experts=2,
        moe_token_dispatcher_type="alltoall",
        bf16=True,
        params_dtype=torch.bfloat16,
        add_bias_linear=False,
        mtp_num_layers=2,
        mtp_use_repeated_layer=True,
    )
    comm = CommOverlapConfig(
        tp_comm_overlap=False, overlap_moe_expert_parallel_comm=True, delay_wgrad_compute=True
    )
    comm.finalize()

    with pytest.raises(AssertionError, match="support delay_wgrad_compute"):
        comm.setup(model, OptimizerConfig(), DistributedDataParallelConfig())


def test_unknown_dp_applies_only_explicit_optimizer_and_ddp_overrides():
    overlap = CommOverlapConfig(tp_comm_overlap=False, overlap_param_gather=False, bucket_size=0)
    optimizer = OptimizerConfig(use_distributed_optimizer=True, overlap_param_gather=True)
    ddp = DistributedDataParallelConfig(overlap_grad_reduce=True, bucket_size=1024)
    overlap.finalize()

    overlap.setup(create_gpt_config(), optimizer, ddp)

    assert overlap.data_parallel_size is None
    assert optimizer.overlap_param_gather is False
    assert ddp.bucket_size == 0
    assert ddp.overlap_grad_reduce is True


@pytest.mark.parametrize("ep_override", [False, None], ids=["explicit-disable", "default-disable"])
def test_delay_wgrad_rejects_effective_ep_overlap_disabled(ep_override):
    model = create_gpt_config(overlap_moe_expert_parallel_comm=True)
    overlap = CommOverlapConfig(
        tp_comm_overlap=False,
        delay_wgrad_compute=True,
        overlap_moe_expert_parallel_comm=ep_override,
    )
    overlap.finalize()

    with pytest.raises(AssertionError, match="overlap_moe_expert_parallel_comm is required"):
        overlap.setup(model, OptimizerConfig(), DistributedDataParallelConfig())


@pytest.mark.parametrize(
    "dp_size, grad_override, existing_grad_reduce, requires_new_te",
    [
        (None, False, True, False),
        (2, False, True, False),
        (2, None, False, True),
        (None, None, True, True),
        (1, None, True, False),
    ],
    ids=["offline-disable", "disable", "derived-enable", "offline-retain", "derived-disable"],
)
def test_delay_wgrad_checks_effective_grad_reduce(
    monkeypatch, dp_size, grad_override, existing_grad_reduce, requires_new_te
):
    model = create_gpt_config(
        expert_model_parallel_size=2,
        num_moe_experts=2,
        moe_token_dispatcher_type="alltoall",
        bf16=True,
        gradient_accumulation_fusion=False,
    )
    optimizer = OptimizerConfig(use_distributed_optimizer=True)
    ddp = DistributedDataParallelConfig(overlap_grad_reduce=existing_grad_reduce)
    overlap = CommOverlapConfig(
        tp_comm_overlap=False,
        data_parallel_size=dp_size,
        delay_wgrad_compute=True,
        overlap_moe_expert_parallel_comm=True,
        overlap_grad_reduce=grad_override,
    )
    overlap.finalize()
    monkeypatch.setattr(comm_overlap_module, "is_te_min_version", lambda version: False)
    monkeypatch.setattr(comm_overlap_module, "get_te_version", lambda: "2.6.0")

    if requires_new_te:
        with pytest.raises(AssertionError, match="required for overlap_grad_reduce"):
            overlap.setup(model, optimizer, ddp)
    else:
        overlap.setup(model, optimizer, ddp)
        assert ddp.overlap_grad_reduce is False
        assert model.transformer.delay_wgrad_compute is True
        assert model.transformer.overlap_moe_expert_parallel_comm is True
