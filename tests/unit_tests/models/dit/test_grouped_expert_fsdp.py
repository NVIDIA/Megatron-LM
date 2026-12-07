# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Native projection-unit lifecycle against independent selected-expert Adam updates."""

import os
import unittest

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.distributed.fsdp.mcore_adapter_v2 import FullyShardedDataParallelV2
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.module import FsdpModule
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.uneven_dtensor import (
    chunk_metadata_by_fqn,
)
from megatron.core.models.dit.multi_head_moe import GroupedExpertLinear
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.distributed.mfsdp_v2.mcore_training_utils import (
    run_forward_backward_on_microbatches,
)


class ProjectionModel(MegatronModule):
    """Checkpoint the child through __call__, retaining native FSDP hooks."""

    def __init__(self, config, experts, width, intermediate):
        super().__init__(config)
        self.projection = GroupedExpertLinear(experts, width, intermediate, torch.bfloat16)

    def forward(self, inputs, offsets):
        """Replay the actual independently sharded projection during backward."""
        return checkpoint(self.projection, inputs, offsets, True, use_reentrant=False)


class TestGroupedExpertFsdp(unittest.TestCase):
    """Two Adam updates include the state-allocation boundary that triggered the OOM."""

    @unittest.skipUnless(
        int(os.environ.get("WORLD_SIZE", "1")) == 2, "requires torchrun with two GPUs"
    )
    def test_two_updates_match_independent_projection(self):
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        try:
            self._check_projection()
        finally:
            parallel_state.destroy_model_parallel()
            dist.destroy_process_group()

    def _check_projection(self):
        # The artifact released-width gate opts into one full 1.007B-parameter
        # projection. Default CI dimensions cover the same empty-expert/sharding logic.
        released = os.environ.get("MCORE_TEST_RELEASED_EXPERT_PROJECTION") == "1"
        experts, width, intermediate = (3072, 256, 1280) if released else (16, 32, 64)
        active_experts, rows_per_expert = 8, 2
        torch.manual_seed(197)
        model_parallel_cuda_manual_seed(197)
        torch.backends.cuda.matmul.allow_tf32 = False
        config = TransformerConfig(
            num_layers=1,
            hidden_size=width,
            num_attention_heads=1,
            kv_channels=width,
            ffn_hidden_size=intermediate,
            bf16=True,
            params_dtype=torch.bfloat16,
            attention_dropout=0,
            hidden_dropout=0,
            gradient_accumulation_fusion=False,
        )
        groups = ProcessGroupCollection.use_mpu_process_groups()
        candidate = ProjectionModel(config, experts, width, intermediate).cuda()
        reference = torch.nn.Parameter(
            candidate.projection.weight[:active_experts].detach().float().clone()
        )
        wrapped = FullyShardedDataParallelV2(
            config=config,
            ddp_config=DistributedDataParallelConfig(
                use_megatron_fsdp=True,
                megatron_fsdp_version=2,
                data_parallel_sharding_strategy="optim_grads_params",
                use_distributed_optimizer=False,
                overlap_grad_reduce=False,
                overlap_param_gather=False,
                suggested_communication_unit_size=0,
                megatron_fsdp_main_params_dtype=torch.float32,
                megatron_fsdp_main_grads_dtype=torch.float32,
                megatron_fsdp_grad_comm_dtype=torch.float32,
            ),
            module=candidate,
            pg_collection=groups,
        )
        self.assertIsInstance(wrapped.module.projection, FsdpModule)
        self.assertFalse(any(group.fsdp_parameters for group in wrapped.module.parameter_groups))
        optimizer = get_megatron_optimizer(
            OptimizerConfig(
                optimizer="adam",
                lr=1e-3,
                weight_decay=0.0,
                bf16=True,
                params_dtype=torch.bfloat16,
                clip_grad=0.01,
                adam_beta1=0.9,
                adam_beta2=0.95,
                use_distributed_optimizer=False,
                use_precision_aware_optimizer=True,
            ),
            [wrapped],
        )
        optimizer.reload_model_params()
        reference_optimizer = torch.optim.AdamW(
            [reference], lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0
        )
        chunks = chunk_metadata_by_fqn(wrapped.module)
        chunk = chunks["projection.weight"]
        self.assertEqual(chunk.offsets[1:], (0, 0))
        self.assertEqual(chunk.sizes[1:], (width, intermediate))
        start, count = chunk.offsets[0], chunk.sizes[0]
        local_weight = wrapped.module.projection.weight
        overlap = max(0, min(active_experts - start, count))
        offsets = torch.full(
            (experts,), active_experts * rows_per_expert, device="cuda", dtype=torch.int32
        )
        offsets[:active_experts] = (
            torch.arange(1, active_experts + 1, device="cuda", dtype=torch.int32) * rows_per_expert
        )
        reports = []
        for step in range(2):
            optimizer.zero_grad()
            reference_optimizer.zero_grad(set_to_none=True)
            inputs = torch.randn(
                active_experts * rows_per_expert, width, device="cuda", dtype=torch.bfloat16
            )
            cotangent = torch.randn(active_experts * rows_per_expert, intermediate, device="cuda")
            output = torch.cat(
                [
                    inputs[i * rows_per_expert : (i + 1) * rows_per_expert].float()
                    @ reference[i].to(torch.bfloat16).float()
                    for i in range(active_experts)
                ]
            )
            expected_loss = (output * cotangent).mean()
            expected_loss.backward()
            losses = run_forward_backward_on_microbatches(
                wrapped, lambda: (wrapped(inputs, offsets) * cotangent).mean()
            )
            torch.testing.assert_close(losses[0], expected_loss.detach(), rtol=1e-4, atol=1e-6)
            gradient = local_weight.grad.to_local()
            if overlap:
                torch.testing.assert_close(
                    gradient[:overlap],
                    reference.grad[start : start + overlap],
                    rtol=1e-2,
                    atol=1e-6,
                )
            self.assertEqual(torch.count_nonzero(gradient[overlap:]).item(), 0)
            expected_norm = torch.nn.utils.clip_grad_norm_([reference], 0.01)
            reference_optimizer.step()
            success, norm, _ = optimizer.step()
            self.assertTrue(success)
            torch.testing.assert_close(
                torch.as_tensor(norm, device="cuda"), expected_norm, rtol=1e-3, atol=1e-6
            )
            if overlap:
                torch.testing.assert_close(
                    local_weight.to_local()[:overlap],
                    reference[start : start + overlap],
                    rtol=1e-3,
                    atol=2e-6,
                )
            reports.append(
                dict(
                    step=step + 1,
                    loss=losses[0].item(),
                    grad_norm=float(norm),
                    allocated=torch.cuda.memory_allocated(),
                    peak=torch.cuda.max_memory_allocated(),
                )
            )
        print(
            {
                "rank": dist.get_rank(),
                "released": released,
                "projection_parameters": experts * width * intermediate,
                "updates": reports,
            },
            flush=True,
        )


if __name__ == "__main__":
    unittest.main()
